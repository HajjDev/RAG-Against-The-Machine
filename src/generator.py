"""Answer generation with the local Qwen/Qwen3-0.6B model."""

import re
from pathlib import Path
from typing import List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as transformers_logging

from .indexer import read_file
from .models import MinimalSource

MODEL_NAME = "Qwen/Qwen3-0.6B"
MAX_CONTEXT_TOKENS = 3000
MIN_SNIPPET_TOKENS = 64
MAX_NEW_TOKENS = 256
NO_CONTEXT_ANSWER = ("I could not find any relevant information in the vLLM "
                     "codebase to answer this question.")
SYSTEM_PROMPT = (
    "You are an expert on the vLLM codebase. Answer the user's question "
    "using only the numbered context snippets taken from the vLLM "
    "repository. Be concise and precise: quote the exact names, values, "
    "commands or code identifiers found in the context. If the context does "
    "not contain the answer, say that you could not find it instead of "
    "guessing."
)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def _pick_device() -> str:
    """Return the fastest available torch device."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class AnswerGenerator:
    """Generate grounded answers from retrieved sources."""

    def __init__(self) -> None:
        """Load the tokenizer and the model (downloaded on first use)."""
        transformers_logging.set_verbosity_error()
        self.device = _pick_device()
        dtype = torch.float32 if self.device == "cpu" else torch.bfloat16
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=dtype)
        self.model = torch.nn.Module.to(model, self.device).eval()

    def build_context(self, sources: List[MinimalSource]) -> str:
        """Concatenate source snippets, best first, within the token budget.

        A snippet that does not fit entirely is truncated to the remaining
        budget; sources whose file cannot be read are skipped.

        Args:
            sources: Retrieved sources, best first.

        Returns:
            The context text, empty if no source could be used.
        """
        blocks: List[str] = []
        remaining = MAX_CONTEXT_TOKENS
        for number, source in enumerate(sources, start=1):
            try:
                text = read_file(Path(source.file_path))
            except OSError:
                continue
            snippet = text[source.first_character_index:
                           source.last_character_index]
            block = f"[{number}] {source.file_path}\n{snippet}"
            ids = self.tokenizer.encode(block, add_special_tokens=False)
            if len(ids) <= remaining:
                blocks.append(block)
                remaining -= len(ids)
                continue
            if remaining >= MIN_SNIPPET_TOKENS:
                blocks.append(str(self.tokenizer.decode(ids[:remaining])))
            break
        return "\n\n".join(blocks)

    def answer(self, question: str, sources: List[MinimalSource]) -> str:
        """Answer a question from its retrieved sources.

        Args:
            question: The question.
            sources: Retrieved sources, best first.

        Returns:
            The generated answer.
        """
        context = self.build_context(sources)
        if not question.strip() or not context.strip():
            return NO_CONTEXT_ANSWER
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",
             "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ]
        prompt = str(self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False))
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            output = self.model.generate(
                **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                repetition_penalty=1.1)
        new_tokens = output[0, inputs["input_ids"].shape[1]:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return _THINK_RE.sub("", str(text)).strip() or NO_CONTEXT_ANSWER
