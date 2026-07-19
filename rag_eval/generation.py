"""Optional generation layer.

The harness runs fully offline: retrieval metrics never need an LLM.
Plug in any OpenAI-compatible endpoint (OpenAI, Groq, Ollama, vLLM) to
also evaluate generated answers for groundedness.
"""
from __future__ import annotations

import os
import re
from typing import Protocol


class LLMClient(Protocol):
    def generate(self, prompt: str) -> str: ...


class StubLLM:
    """Deterministic placeholder so the full pipeline runs without a key.
    Returns the highest-scoring retrieved chunk verbatim as the 'answer'.
    """

    def __init__(self):
        self.context = ""

    def generate(self, prompt: str) -> str:
        return self.context


class OpenAICompatibleLLM:
    """Any OpenAI-compatible API. Set env vars:
        LLM_BASE_URL   e.g. https://api.groq.com/openai/v1  or http://localhost:11434/v1
        LLM_API_KEY
        LLM_MODEL      e.g. llama-3.1-8b-instant
    """

    def __init__(self):
        from openai import OpenAI  # pip install openai
        self.client = OpenAI(base_url=os.environ["LLM_BASE_URL"],
                             api_key=os.environ.get("LLM_API_KEY", "none"))
        self.model = os.environ["LLM_MODEL"]

    def generate(self, prompt: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0)
        return resp.choices[0].message.content


RAG_PROMPT = """Answer the question using ONLY the context below.
If the context does not contain the answer, say "I don't know."

Context:
{context}

Question: {question}
Answer:"""


def token_set(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def groundedness(answer: str, context: str) -> float:
    """Fraction of answer tokens present in the retrieved context.

    Crude proxy: 1.0 means every answer token appears in the context
    (no invented vocabulary); low values suggest hallucinated content.
    A proper implementation would use claim-level NLI or LLM-as-judge.
    """
    ans = token_set(answer)
    if not ans:
        return 0.0
    return len(ans & token_set(context)) / len(ans)
