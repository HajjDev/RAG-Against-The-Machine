*This project has been created as part of the 42 curriculum by cel-hajj.*

# RAG against the machine

## Description

This project is a **Retrieval-Augmented Generation (RAG)** system that answers
questions about the [vLLM](https://github.com/vllm-project/vllm) 0.10.1
codebase. A language model only knows what it was trained on; instead of
retraining it, a RAG system looks up the relevant information at question
time and hands it to the model.

The pipeline has four stages:

1. **Indexing** – every Python, Markdown and text file of the repository is
   split into chunks of at most 2000 characters and stored in a BM25 index.
2. **Retrieval** – a question is matched against the index and the top-k
   chunks are returned as source locations (file path + character range).
3. **Augmenting** – the retrieved snippets are read back from disk and packed
   into the model's context, within a token budget.
4. **Generation** – the local model `Qwen/Qwen3-0.6B` writes an answer grounded
   in those snippets.

Retrieval quality is measured with **recall@k** against reference datasets.

## Instructions

### Requirements

- Python 3.10 or later and [uv](https://docs.astral.sh/uv/).
- A few GB of free disk space (PyTorch and the model weights). The model is
  downloaded from Hugging Face on the first `answer` / `answer_dataset` run.

### Installation

```bash
make install          # runs: uv sync
```

### Expected layout

```
src/                                        the Python package (python -m src)
data/raw/vllm-0.10.1/                       the corpus to index
data/processed/                             the index (created by `index`)
data/datasets/UnansweredQuestions/          questions to search / answer
data/datasets/AnsweredQuestions/            the same questions with references
data/output/search_results/<Scope>/         output of search_dataset
data/output/search_results_and_answer/<Scope>/  output of answer_dataset
```

### Commands

Every command is run as `uv run python -m src <command> [options]`
(or `make run ARGS="<command> [options]"`; `make debug ARGS=...` runs it
under `pdb`).

| Command | Options | Description |
|---|---|---|
| `index` | `--max_chunk_size 2000` `--raw_dir data/raw` `--processed_dir data/processed` | Chunk the corpus and save the index |
| `search <query>` | `--k 10` `--processed_dir` | Print the top-k sources of one query |
| `search_dataset` | `--dataset_path` `--k 10` `--save_directory data/output/search_results` `--processed_dir` | Search a whole dataset, write a `StudentSearchResults` JSON |
| `answer <query>` | `--k 10` `--processed_dir` | Answer one query from its retrieved sources |
| `answer_dataset` | `--student_search_results_path` `--save_directory data/output/search_results_and_answer` | Answer every question of a search results file, write a `StudentSearchResultsAndAnswer` JSON |
| `evaluate` | `--student_search_results_path` `--dataset_path` | Print recall@1/3/5/10 against a ground-truth dataset |

The output file of `search_dataset` and `answer_dataset` takes the name of
the input file and is written in `--save_directory`.

Other Makefile rules: `make lint` (flake8 + mypy) and `make clean`.

## Example usage

```bash
# 1. Build the index (about 10 seconds)
uv run python -m src index --max_chunk_size 2000
# Indexed 13786 chunks in 9.3s
# Ingestion complete! Indices saved under data/processed/

# 2. Search a single question
uv run python -m src search "How do I dynamically load a LoRA adapter?" --k 3
# 1. data/raw/vllm-0.10.1/docs/features/lora.md [4695:6100]
# 2. data/raw/vllm-0.10.1/docs/features/lora.md [6100:8082]
# 3. data/raw/vllm-0.10.1/vllm/plugins/lora_resolvers/README.md [0:830]

# 3. Search a whole dataset
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 --save_directory data/output/search_results/UnansweredQuestions

# 4. Evaluate it (own implementation, or the provided moulinette)
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
# Recall@1: 0.680 Recall@3: 0.820 Recall@5: 0.870 Recall@10: 0.900

# 5. Answer a single question
uv run python -m src answer "What HTTP endpoint is used to dynamically load a LoRA adapter in vLLM?" --k 5
# The HTTP endpoint used to dynamically load a LoRA adapter in vLLM is `/v1/load_lora_adapter`.

# 6. Answer a whole dataset
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

## System architecture

```
data/raw ──► indexer.py ──► chunking.py ──► tokenizer.py ──► bm25.py ──► data/processed
                                                                │
question ──────────────────────────────────► tokenizer.py ──► bm25.py (search)
                                                                │ top-k sources
                                                                ▼
                                   generator.py (read snippets, token budget, Qwen3)
                                                                │
                                                                ▼
                                                    answer + sources (JSON)
```

| Module | Role |
|---|---|
| `src/__main__.py` | Python Fire CLI; validates arguments and turns every error into a one-line message (no traceback) |
| `src/models.py` | Pydantic models exchanged between stages (`MinimalSource`, `RagDataset`, `StudentSearchResults`, …) |
| `src/chunking.py` | The Python and Markdown/text chunking strategies |
| `src/tokenizer.py` | Tokenizer shared by indexing and querying |
| `src/indexer.py` | Walks `data/raw`, reads and chunks each file, builds the index |
| `src/bm25.py` | BM25 index: build, save/load, search |
| `src/generator.py` | Builds the context and generates the answer with Qwen3-0.6B |
| `src/data_io.py` | Reads/validates and writes the JSON files |
| `src/evaluation.py` | Recall@k (same file + IoU ≥ 0.05) |

## Chunking strategy

All `.py`, `.md` and `.txt` files of the repository are indexed (1969 files).
Files are read with `newline=""` so that character offsets match the
reference sources exactly, even in files with `\r\n` line endings.

Both strategies use the same recursive algorithm, driven by a list of
boundary levels from the coarsest to the finest:

- **Python code** (`chunk_python`, based on the `ast` module): top-level
  statements (functions, classes, imports…), then statements directly inside
  a class or function (methods), then blank lines, then single lines.
  Decorators and the comment lines right above a definition stay attached
  to it. A file that cannot be parsed falls back to text chunking.
- **Markdown** (`chunk_markdown`): section headings (`#` lines inside code
  fences are ignored), then paragraphs, then lines.
- **Plain text** (`chunk_text`): paragraphs, then lines.

A span longer than `--max_chunk_size` is cut at the boundaries of the current
level, each piece is split again with the next level (as a last resort a very
long line is cut every `max_chunk_size` characters), and consecutive small
pieces are merged back while they fit. Chunks therefore never exceed the
limit (the moulinette rejects sources over 2000 characters), never overlap,
lose no text, and end at the most meaningful boundary available (a whole
function, a whole section).

A chunk cut out of a long section or class loses the title that says what it
is about. Each chunk therefore gets a **context**, indexed with its text (but
not part of the returned character range):

- Markdown (`markdown_context`): the titles of the enclosing sections, e.g. a
  paragraph deep in `lora.md` is indexed with "LoRA Adapters" and
  "Dynamically serving LoRA Adapters".
- Python (`python_context`): the name of the top-level class or function the
  chunk starts inside, so a chunk holding only methods keeps its class name.

## Retrieval method

Retrieval uses **BM25** (`k1 = 1.5`, `b = 0.75`):

```
score(q, d) = Σ_t∈q  idf(t) · tf(t,d) · (k1 + 1) / (tf(t,d) + k1 · (1 − b + b · |d| / avgdl))
idf(t)      = ln(1 + (N − df(t) + 0.5) / (df(t) + 0.5))
```

- **Tokenization** keeps each word whole *and* adds the parts of compound
  identifiers: `fused_moe` → `fused_moe fused moe`, `LoRARequest` →
  `lorarequest lo ra request`. A question that quotes an identifier verbatim
  and a question that paraphrases it both match. Common English stop words
  (`what`, `how`, `the`, `is`…) are dropped: every question contains them
  and they only add noise to the scores.
- **The file path and the chunk context are indexed with the chunk text**:
  names like `docs/features/lora.md` or `fused_moe/fused_batched_moe.py`,
  section titles and class names are strong hints of what a chunk is about.
- **Ranking**: the BM25 weight of every (chunk, term) pair is precomputed at
  indexing time in a sparse matrix (SciPy CSC, one row per chunk, one column
  per term). Scoring a query is the sum of the columns of its terms; the
  top-k chunks are selected with `numpy.argpartition`. Chunks sharing no term
  with the query are never returned, so an empty or nonsensical query yields
  no result.

## Answer generation

`Qwen/Qwen3-0.6B` runs locally with `transformers` (CUDA, Apple MPS or CPU).
The retrieved snippets are added in rank order, each prefixed with its number
and file path, until a budget of 3000 tokens is reached (the last snippet is
truncated to fit). The system prompt asks the model to answer only from the
context, to quote exact names and values, and to say so when the answer is
not in the context. Thinking mode is disabled (`enable_thinking=False`),
decoding is greedy (deterministic) with a repetition penalty of 1.1 and at
most 256 new tokens. If no source is found, a fixed "could not find" answer
is returned instead of letting the model guess.

## Performance analysis

Measured on the public datasets (`UnansweredQuestions` searched with
`--k 10`, scored against `AnsweredQuestions`). The provided moulinette
reports exactly the same values as the `evaluate` command.

| Dataset | Recall@1 | Recall@3 | **Recall@5** | Recall@10 | Required |
|---|---|---|---|---|---|
| Docs (100 questions) | 0.680 | 0.820 | **0.870** | 0.900 | ≥ 0.80 |
| Code (99 questions) | 0.566 | 0.788 | **0.879** | 0.919 | ≥ 0.50 |

Effect of the indexing choices on recall@5 (docs / code):

| Configuration | Docs | Code |
|---|---|---|
| Chunk text + file path | 0.84 | 0.81 |
| + stop words removed | 0.87 | 0.82 |
| + section / class context (final) | **0.87** | **0.88** |
| Final without the file path | 0.87 | 0.76 |

Effect of `--max_chunk_size` on recall@5:

| `--max_chunk_size` | Chunks | Docs | Code |
|---|---|---|---|
| **2000 (default)** | 13786 | **0.87** | **0.88** |
| 1500 | 18097 | 0.86 | 0.84 |
| 1000 | 26893 | 0.85 | 0.84 |
| 500 | 52900 | 0.82 | 0.84 |

Larger chunks give BM25 more context to match (a whole function or section),
and the IoU threshold of 0.05 is easily reached by a 2000-character chunk
covering the reference span. Recall decreases slowly with smaller chunks,
so 2000 is the default.

Timings (Apple Silicon laptop):

| Step | Time | Limit |
|---|---|---|
| `index` (1969 files) | ~10 s | 5 min |
| `search_dataset` (100 questions, index loading included) | < 1 s | 90 s for 200 |
| `answer` (one question, model loading included) | ~15 s | – |
| `answer_dataset` (100 questions) | ~17 min (~10 s per question, Apple MPS) | – |

## Design decisions

- **BM25 rather than TF-IDF**: term-frequency saturation and length
  normalisation suit chunks of very different sizes (a one-line constant vs
  a 2000-character function).
- **Precomputed sparse weight matrix**: no dependency on a search engine,
  the index is three files (`bm25_weights.npz`, `vocabulary.json`,
  `chunks.json`), and 100 queries are scored in a few milliseconds.
- **Structure-aware, non-overlapping chunks**: the chunk boundaries follow
  the code and document structure, which keeps related lines together
  without duplicating text in the index.
- **One recursive splitter for both strategies**: only the boundary levels
  differ between Python and Markdown, so the "never exceed the limit"
  guarantee lives in a single place.
- **Pydantic for every exchanged file**: datasets and results are validated
  on load, so a malformed file gives a clear error instead of a crash.
- **Errors never crash the CLI**: arguments are validated (`k` and
  `max_chunk_size` must be positive integers, queries non-empty) and the CLI
  entry point turns any exception into `Error: <message>` with exit code 1.

## Challenges faced

- **Questions and code use different words.** A question says "fused batched
  MoE layer" while the code says `fused_batched_moe`. Splitting identifiers
  into parts while keeping the full identifier, and indexing file paths,
  fixed most of these misses.
- **Chunks without their title.** A chunk in the middle of a long section or
  class does not contain the words that name its topic; indexing the
  enclosing section titles and class name with it fixed many code misses
  (code recall@5 from 0.82 to 0.88).
- **Character offsets.** Opening files in text mode converts `\r\n` to `\n`
  and shifts offsets; reading with `newline=""` keeps them identical to the
  reference.
- **The 2000-character hard limit.** A single oversized source invalidates
  the whole output, so the splitter has a last-resort character cut and the
  limit is checked on the whole corpus.
- **A small model.** Qwen3-0.6B sometimes answers wrongly when the right
  snippet is not retrieved. The prompt pushes it to stay in the context and
  to admit when the answer is missing, and answers are generated
  deterministically.
- **The moulinette is a Linux binary.** It was run in an `ubuntu:22.04`
  Docker container to check the results on macOS.

## Resources

- S. Robertson, H. Zaragoza, *The Probabilistic Relevance Framework: BM25
  and Beyond* (2009).
- P. Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive
  NLP Tasks* (2020), [arXiv:2005.11401](https://arxiv.org/abs/2005.11401).
- C. Manning, P. Raghavan, H. Schütze, *Introduction to Information
  Retrieval*, chapters 6 and 11 (TF-IDF, BM25).
- [Python `ast` module](https://docs.python.org/3/library/ast.html),
  [SciPy sparse matrices](https://docs.scipy.org/doc/scipy/reference/sparse.html),
  [Pydantic](https://docs.pydantic.dev/), [Python Fire](https://github.com/google/python-fire),
  [Hugging Face Transformers](https://huggingface.co/docs/transformers),
  [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B).

### Use of AI

An AI assistant (Claude Code) was used to read the subject, plan the
phases and to draft this README.
