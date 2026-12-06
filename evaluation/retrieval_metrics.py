"""Retrieval metrics: precision@k, recall@k, MRR@k and NDCG@k.

Relevance is judged at the CHUNK level. A retrieved chunk is relevant when it
contains the gold evidence span for the question (see `chunk_covers_evidence`).
Each chunk is identified by a unique id, ``"<doc_id>::<chunk_index>"``.

Definitions (binary relevance, ranked list = chunks in retrieval order):

* precision@k : relevant chunks in the top k / k
* recall@k    : evidence spans covered by at least one top-k chunk / total spans
                (with one evidence span per question this is the "hit rate")
* MRR@k       : 1 / rank of the first relevant chunk within the top k, else 0
* NDCG@k      : DCG@k / IDCG@k with gains of 1 for relevant chunks. IDCG assumes
                min(#relevant chunks in the index, k) relevant chunks up front.

Note: because overlapping chunks can both contain the same sentence, there can
be more than one relevant chunk per question. When a question has exactly one
relevant chunk, the maximum possible precision@k is 1/k, which is expected.
"""

from __future__ import annotations

import math
import re
from typing import Dict, Iterable, List, Optional, Sequence, Set

_TOKEN = re.compile(r"[a-z0-9]+")

# Small stop-word list so common words do not inflate token overlap.
_STOP = {
    "a", "an", "the", "of", "to", "in", "on", "at", "by", "for", "and", "or",
    "is", "was", "are", "were", "it", "its", "that", "this", "with", "as",
    "be", "from", "has", "have", "had", "than", "their", "they", "which",
}


def normalize_text(text: str) -> str:
    """Lower-case and collapse everything that is not a letter or digit."""
    return " ".join(_TOKEN.findall(text.lower()))


def _content_tokens(text: str) -> Set[str]:
    return {t for t in _TOKEN.findall(text.lower()) if t not in _STOP}


def chunk_covers_evidence(
    chunk_text: str,
    evidence: str,
    answer_key: str = "",
    min_overlap: float = 0.3,
) -> bool:
    """True if `chunk_text` contains (most of) the `evidence` sentence.

    1. Exact containment after normalisation -> relevant.
    2. Otherwise the chunk may hold only part of a sentence that was split at a
       chunk boundary. It then counts when it contains the short `answer_key`
       AND at least `min_overlap` (default 30%) of the evidence's content words.
       Without an answer key a stricter 0.8 overlap is required.
    """
    norm_chunk = normalize_text(chunk_text)
    norm_evid = normalize_text(evidence)
    if not norm_evid:
        return False
    if norm_evid in norm_chunk:
        return True

    ev_tokens = _content_tokens(evidence)
    if not ev_tokens:
        return False
    overlap = len(ev_tokens & _content_tokens(chunk_text)) / len(ev_tokens)

    key = normalize_text(answer_key)
    if key:
        return key in norm_chunk and overlap >= min_overlap
    return overlap >= 0.8


# ---------------------------------------------------------------- metrics ---

def _gold_union(gold_by_span: Sequence[Set[str]]) -> Set[str]:
    out: Set[str] = set()
    for s in gold_by_span:
        out |= s
    return out


def precision_at_k(retrieved: Sequence[str], gold_by_span: Sequence[Set[str]], k: int) -> Optional[float]:
    gold = _gold_union(gold_by_span)
    if not gold or k <= 0:
        return None
    return sum(1 for uid in retrieved[:k] if uid in gold) / k


def recall_at_k(retrieved: Sequence[str], gold_by_span: Sequence[Set[str]], k: int) -> Optional[float]:
    spans = [s for s in gold_by_span if s]
    if not spans or k <= 0:
        return None
    top = set(retrieved[:k])
    return sum(1 for s in spans if top & s) / len(spans)


def mrr_at_k(retrieved: Sequence[str], gold_by_span: Sequence[Set[str]], k: int) -> Optional[float]:
    gold = _gold_union(gold_by_span)
    if not gold or k <= 0:
        return None
    for rank, uid in enumerate(retrieved[:k], start=1):
        if uid in gold:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], gold_by_span: Sequence[Set[str]], k: int) -> Optional[float]:
    gold = _gold_union(gold_by_span)
    if not gold or k <= 0:
        return None
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, uid in enumerate(retrieved[:k], start=1)
        if uid in gold
    )
    ideal_hits = min(len(gold), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else None


def retrieval_scores(
    retrieved: Sequence[str],
    gold_by_span: Sequence[Set[str]],
    ks: Iterable[int] = (1, 3, 4, 5, 10),
) -> Dict[str, Optional[float]]:
    """All four metrics at every k, as a flat dict such as ``{"precision@4": 0.25}``."""
    scores: Dict[str, Optional[float]] = {}
    for k in ks:
        scores[f"precision@{k}"] = precision_at_k(retrieved, gold_by_span, k)
        scores[f"recall@{k}"] = recall_at_k(retrieved, gold_by_span, k)
        scores[f"mrr@{k}"] = mrr_at_k(retrieved, gold_by_span, k)
        scores[f"ndcg@{k}"] = ndcg_at_k(retrieved, gold_by_span, k)
    return scores


def mean_ignore_none(values: Iterable[Optional[float]]) -> Optional[float]:
    vals: List[float] = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return sum(vals) / len(vals) if vals else None
