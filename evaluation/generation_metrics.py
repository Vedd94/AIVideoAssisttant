"""Generation metrics: faithfulness, answer relevancy and answer correctness.

These follow the well-known Ragas definitions but are implemented directly on
top of LangChain, so no extra dependency is needed.

* Faithfulness       - share of the claims in the answer that are supported by the
                       retrieved context (hallucination check).
* Answer relevancy   - how well the answer addresses the question. An LLM writes
                       questions the answer could be replying to; the score is the
                       mean cosine similarity between those and the real question.
* Answer correctness - 0.75 * factual F1 (answer vs ground truth, judged by an LLM)
                       + 0.25 * semantic similarity (embedding cosine).

Unanswerable questions (the correct behaviour is to refuse) are scored by a
simple rule: a refusal is correct, anything else is wrong.

IMPORTANT: a small judge model (e.g. qwen2.5:3b) gives noisy scores. For numbers
you intend to report, use a stronger judge such as ``--judge mistral:mistral-large-latest``
or a larger Ollama model.
"""

from __future__ import annotations

import json
import re
from typing import Any, List, Optional, Sequence

import numpy as np

REFUSAL_MARKERS = (
    "could not find", "couldn't find", "cannot find", "can't find", "unable to find",
    "not found in", "no information", "not mentioned", "does not mention",
    "doesn't mention", "not provided", "not specified", "not stated",
    "does not say", "doesn't say", "not available in",
)


def is_refusal(answer: str) -> bool:
    a = (answer or "").lower()
    return any(m in a for m in REFUSAL_MARKERS)


def _extract_json(raw: str) -> Any:
    """Parse JSON from an LLM reply, tolerating code fences and surrounding text."""
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    start, end = raw.find("{"), raw.rfind("}")
    if start != -1 and end > start:
        return json.loads(raw[start:end + 1])
    raise ValueError("no JSON object found in model output")


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom else 0.0


def _as_str_list(value: Any) -> List[str]:
    if not isinstance(value, list):
        return []
    return [str(v).strip() for v in value if str(v).strip()]


class RagasStyleJudge:
    """LLM judge + embedding model used by all three generation metrics."""

    def __init__(self, embeddings, model: str = "qwen2.5:3b", provider: str = "ollama", llm=None):
        """`llm` can be any LangChain chat model (handy for tests); otherwise one is built."""
        self.embeddings = embeddings
        if llm is not None:
            self.llm = llm
        elif provider == "ollama":
            from langchain_ollama import ChatOllama
            self.llm = ChatOllama(model=model, temperature=0.0, format="json")
        elif provider == "mistral":
            from langchain_mistralai import ChatMistralAI
            self.llm = ChatMistralAI(model=model, temperature=0.0)
        else:
            raise ValueError(f"unknown judge provider: {provider!r} (use 'ollama' or 'mistral')")

    # ----------------------------------------------------------- plumbing --
    def _ask_json(self, prompt: str, retries: int = 2) -> Optional[dict]:
        for _ in range(retries + 1):
            try:
                data = _extract_json(self.llm.invoke(prompt).content)
                if isinstance(data, dict):
                    return data
            except Exception:
                continue
        return None

    # --------------------------------------------------------- faithfulness --
    def faithfulness(self, answer: str, contexts: Sequence[str]) -> Optional[float]:
        if is_refusal(answer):
            return 1.0  # a refusal asserts nothing, so nothing can be unsupported

        data = self._ask_json(
            "Break the ANSWER into short, self-contained factual statements. "
            "Resolve pronouns so each statement stands alone. "
            'Respond with JSON only: {"statements": ["...", "..."]}\n\n'
            f"ANSWER:\n{answer}"
        )
        statements = _as_str_list((data or {}).get("statements"))
        if not statements:
            return None

        numbered = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(statements))
        verdict = self._ask_json(
            "For each numbered STATEMENT decide whether it can be directly inferred "
            "from the CONTEXT alone. Do not use outside knowledge. "
            'Respond with JSON only: {"verdicts": [{"id": 1, "supported": true}, ...]}\n\n'
            f"CONTEXT:\n{chr(10).join(contexts)}\n\nSTATEMENTS:\n{numbered}"
        )
        items = (verdict or {}).get("verdicts")
        if not isinstance(items, list) or not items:
            return None
        supported = sum(
            1 for it in items[: len(statements)]
            if isinstance(it, dict) and str(it.get("supported")).lower() in ("true", "yes", "1")
        )
        return supported / len(statements)

    # ----------------------------------------------------- answer relevancy --
    def answer_relevancy(self, question: str, answer: str, n: int = 3) -> Optional[float]:
        if is_refusal(answer):
            return 0.0  # non-committal answers do not address the question
        data = self._ask_json(
            f"Write {n} different questions that the following ANSWER could be a direct reply to. "
            'Respond with JSON only: {"questions": ["...", "..."]}\n\n'
            f"ANSWER:\n{answer}"
        )
        generated = _as_str_list((data or {}).get("questions"))[:n]
        if not generated:
            return None
        q_vec = self.embeddings.embed_query(question)
        sims = [_cosine(q_vec, v) for v in self.embeddings.embed_documents(generated)]
        return float(np.clip(np.mean(sims), 0.0, 1.0))

    # --------------------------------------------------- answer correctness --
    def answer_correctness(
        self, question: str, answer: str, ground_truth: str,
        answerable: bool = True, w_fact: float = 0.75, w_sem: float = 0.25,
    ) -> Optional[float]:
        if not answerable:
            return 1.0 if is_refusal(answer) else 0.0
        if is_refusal(answer):
            return 0.0

        data = self._ask_json(
            "Compare the ANSWER with the GROUND TRUTH for the QUESTION. Classify statements:\n"
            "- TP: statements in the ANSWER that are also supported by the GROUND TRUTH\n"
            "- FP: statements in the ANSWER that are NOT supported by the GROUND TRUTH\n"
            "- FN: statements in the GROUND TRUTH that are missing from the ANSWER\n"
            'Respond with JSON only: {"TP": [...], "FP": [...], "FN": [...]}\n\n'
            f"QUESTION: {question}\nANSWER: {answer}\nGROUND TRUTH: {ground_truth}"
        )
        if not data:
            return None
        tp, fp, fn = (len(_as_str_list(data.get(k))) for k in ("TP", "FP", "FN"))
        f1 = tp / (tp + 0.5 * (fp + fn)) if (tp + fp + fn) else 0.0

        a_vec, g_vec = self.embeddings.embed_documents([answer, ground_truth])
        sim = max(0.0, _cosine(a_vec, g_vec))
        return w_fact * f1 + w_sem * sim
