"""Evaluate the RAG pipeline on the synthetic benchmark.

Run from the repository root (see the README section in the chat for details):

    # 1) retrieval only: fast, needs no LLM
    python -m evaluation.run_evaluation --retrieval-only

    # 2) full run: retrieval + answer generation + LLM-judged metrics
    python -m evaluation.run_evaluation --judge ollama:qwen2.5:3b

    # quick smoke test on 20 evenly spaced questions
    python -m evaluation.run_evaluation --sample 20

Scopes
    corpus   (default) one index over all 20 transcripts, so retrieval has to pick
             the right chunk out of ~80 and from topically similar talks.
    per-doc  one index per transcript, exactly like the Streamlit app, where a
             single video is indexed at a time. With ~4 chunks per transcript and
             k=4 this is close to trivial, so use it as a sanity check only.

Outputs (in --out-dir, default evaluation/results/):
    per_question.jsonl / per_question.csv   one row per question
    summary.json                            overall + per-domain + per-type means
"""

from __future__ import annotations

import argparse
import csv
import json
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

from .generation_metrics import RagasStyleJudge, is_refusal
from .retrieval_metrics import chunk_covers_evidence, mean_ignore_none, retrieval_scores

EVAL_DIR = Path(__file__).parent
DEFAULT_BENCHMARK = EVAL_DIR / "data" / "benchmark.jsonl"
DEFAULT_TRANSCRIPTS = EVAL_DIR / "data" / "transcripts"
DEFAULT_OUT = EVAL_DIR / "results"

GEN_KEYS = ("faithfulness", "answer_relevancy", "answer_correctness")
RETRIEVAL_PREFIXES = ("precision@", "recall@", "mrr@", "ndcg@")


# ------------------------------------------------------------------- IO -----
def load_benchmark(path: Path) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_transcripts(directory: Path) -> Dict[str, str]:
    return {p.stem: p.read_text(encoding="utf-8") for p in sorted(directory.glob("*.txt"))}


def spread_sample(items: List[dict], n: int) -> List[dict]:
    """n evenly spaced items, so a smoke test still touches every topic."""
    if n <= 0 or n >= len(items):
        return items
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]


# ---------------------------------------------------------------- indexes ---
def build_indexes(transcripts: Dict[str, str], doc_ids: List[str], scope: str, embeddings):
    """Returns (stores, chunks_by_doc, store_key_for_doc).

    Chunking goes through core.vector_store.chunk_transcript, i.e. the exact same
    splitter settings (500 / 50) and embedding model the application uses.
    """
    from langchain_chroma import Chroma

    from core.vector_store import chunk_transcript

    run_id = uuid.uuid4().hex[:8]  # Chroma's in-memory client is shared per process
    chunks_by_doc = {}
    for doc_id in doc_ids:
        chunks = chunk_transcript(transcripts[doc_id], {"doc_id": doc_id})
        for c in chunks:
            c.metadata["uid"] = f"{doc_id}::{c.metadata['chunk_index']}"
        chunks_by_doc[doc_id] = chunks

    stores, key_for_doc = {}, {}
    if scope == "corpus":
        all_chunks = [c for d in doc_ids for c in chunks_by_doc[d]]
        stores["corpus"] = Chroma.from_documents(
            all_chunks, embedding=embeddings, collection_name=f"eval_corpus_{run_id}"
        )
        key_for_doc = {d: "corpus" for d in doc_ids}
    else:
        for d in doc_ids:
            stores[d] = Chroma.from_documents(
                chunks_by_doc[d], embedding=embeddings, collection_name=f"eval_{d}_{run_id}"
            )
            key_for_doc[d] = d
    return stores, chunks_by_doc, key_for_doc


# ----------------------------------------------------------------- core -----
def gold_chunk_sets(q: dict, chunks: list) -> List[set]:
    """For each evidence span, the ids of chunks (of the gold transcript) that contain it."""
    spans = q.get("evidence", [])
    key = q.get("answer_key", "") if len(spans) == 1 else ""
    return [
        {c.metadata["uid"] for c in chunks if chunk_covers_evidence(c.page_content, span, key)}
        for span in spans
    ]


def run_evaluation(args, embeddings=None, llm=None, judge_llm=None) -> dict:
    """`embeddings`, `llm` and `judge_llm` can be injected (used by the tests)."""
    from tqdm import tqdm

    questions = spread_sample(load_benchmark(Path(args.benchmark)), args.sample)
    transcripts = load_transcripts(Path(args.transcripts_dir))
    ks = sorted({int(k) for k in args.ks.split(",")} | {args.gen_k})
    kmax = max(ks)

    if embeddings is None:
        from core.vector_store import get_embeddings
        embeddings = get_embeddings()

    doc_ids = sorted({q["doc_id"] for q in questions})
    stores, chunks_by_doc, key_for_doc = build_indexes(transcripts, doc_ids, args.scope, embeddings)
    n_chunks = sum(len(c) for c in chunks_by_doc.values())
    print(f"Indexed {n_chunks} chunks from {len(doc_ids)} transcripts (scope={args.scope}).")

    judge = None
    if not args.retrieval_only:
        if llm is None:
            from core.rag_engine import get_llm
            llm = get_llm()
        provider, _, model = args.judge.partition(":")
        judge = RagasStyleJudge(embeddings, model=model, provider=provider, llm=judge_llm)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "per_question.jsonl"

    done: Dict[str, dict] = {}
    if args.resume and jsonl_path.exists():
        with open(jsonl_path, encoding="utf-8") as f:
            done = {r["id"]: r for r in map(json.loads, filter(str.strip, f))}
        print(f"Resuming: {len(done)} questions already scored.")

    rows: List[dict] = []
    with open(jsonl_path, "a" if args.resume else "w", encoding="utf-8") as sink:
        for q in tqdm(questions, desc="Evaluating"):
            if q["id"] in done:
                rows.append(done[q["id"]])
                continue

            row = {k: q[k] for k in ("id", "doc_id", "domain", "type", "question", "answerable")}
            store = stores[key_for_doc[q["doc_id"]]]

            # ---------------------------------------------------- retrieval --
            ranked = store.similarity_search(q["question"], k=kmax)
            retrieved = [d.metadata["uid"] for d in ranked]
            row["retrieved"] = retrieved[: args.gen_k]

            if q["answerable"]:
                gold = gold_chunk_sets(q, chunks_by_doc[q["doc_id"]])
                row["num_gold_chunks"] = len(set().union(*gold)) if gold else 0
                if row["num_gold_chunks"] == 0:
                    print(f"  warning: no gold chunk found for {q['id']} (check the data/chunking)")
                row.update(retrieval_scores(retrieved, gold, ks))

            # --------------------------------------------------- generation --
            if judge is not None:
                try:
                    top = ranked[: args.gen_k]
                    from core.rag_engine import generate_answer

                    t0 = time.time()
                    answer = generate_answer(q["question"], top, llm)
                    row["latency_s"] = round(time.time() - t0, 2)
                    row["answer"] = answer
                    row["refused"] = is_refusal(answer)

                    contexts = [d.page_content for d in top]
                    row["faithfulness"] = judge.faithfulness(answer, contexts)
                    row["answer_relevancy"] = (
                        judge.answer_relevancy(q["question"], answer) if q["answerable"] else None
                    )
                    row["answer_correctness"] = judge.answer_correctness(
                        q["question"], answer, q["ground_truth"], q["answerable"]
                    )
                except Exception as exc:  # keep going; record the failure
                    row["error"] = f"{type(exc).__name__}: {exc}"

            rows.append(row)
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")
            sink.flush()

    summary = summarize(rows, ks, args)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_csv(rows, out_dir / "per_question.csv")
    print_report(summary, ks, args)

    for store in stores.values():  # tidy up the in-memory collections
        try:
            store.delete_collection()
        except Exception:
            pass
    return summary


# ------------------------------------------------------------- reporting ----
def _metric_keys(rows: List[dict]) -> List[str]:
    keys = {k for r in rows for k in r if k.startswith(RETRIEVAL_PREFIXES) or k in GEN_KEYS}
    return sorted(keys, key=lambda k: (k in GEN_KEYS, k))


def _means(rows: List[dict], keys: List[str]) -> dict:
    return {k: mean_ignore_none(r.get(k) for r in rows) for k in keys}


def summarize(rows: List[dict], ks: List[int], args) -> dict:
    keys = _metric_keys(rows)
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]

    def grouped(field: str) -> dict:
        groups = defaultdict(list)
        for r in rows:
            groups[r[field]].append(r)
        return {g: {"n": len(rs), **_means(rs, keys)} for g, rs in sorted(groups.items())}

    summary = {
        "config": {
            "scope": args.scope, "ks": ks, "gen_k": args.gen_k,
            "judge": None if args.retrieval_only else args.judge,
        },
        "num_questions": len(rows),
        "num_answerable": len(answerable),
        "num_unanswerable": len(unanswerable),
        "overall": _means(rows, keys),
        "by_domain": grouped("domain"),
        "by_type": grouped("type"),
        "errors": sum(1 for r in rows if "error" in r),
    }
    if not args.retrieval_only:
        summary["refusal"] = {
            "correct_refusal_rate_on_unanswerable": mean_ignore_none(
                float(r.get("refused", False)) for r in unanswerable if "refused" in r),
            "false_refusal_rate_on_answerable": mean_ignore_none(
                float(r.get("refused", False)) for r in answerable if "refused" in r),
        }
    return summary


def _fmt(v: Optional[float]) -> str:
    return "  n/a" if v is None else f"{v:.3f}"


def print_report(summary: dict, ks: List[int], args) -> None:
    ov = summary["overall"]
    print("\n=== RAG evaluation ===")
    print(f"questions: {summary['num_questions']} "
          f"({summary['num_answerable']} answerable, {summary['num_unanswerable']} unanswerable)"
          f"   scope: {args.scope}   errors: {summary['errors']}")
    print("\nRetrieval (answerable questions)")
    print(f"{'k':>4} | {'precision@k':>11} | {'recall@k':>8} | {'MRR@k':>6} | {'NDCG@k':>6}")
    for k in ks:
        print(f"{k:>4} | {_fmt(ov.get(f'precision@{k}')):>11} | {_fmt(ov.get(f'recall@{k}')):>8} | "
              f"{_fmt(ov.get(f'mrr@{k}')):>6} | {_fmt(ov.get(f'ndcg@{k}')):>6}")
    if not args.retrieval_only:
        print("\nGeneration")
        for k in GEN_KEYS:
            print(f"  {k:<20} {_fmt(ov.get(k))}")
        for name, v in summary.get("refusal", {}).items():
            print(f"  {name:<42} {_fmt(v)}")
    print(f"\nDetails: {Path(args.out_dir) / 'summary.json'}")


def write_csv(rows: List[dict], path: Path) -> None:
    flat = [{**r, "retrieved": "|".join(r.get("retrieved", []))} for r in rows]
    cols: List[str] = []
    for r in flat:
        cols.extend(k for k in r if k not in cols)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(flat)


# ------------------------------------------------------------------ CLI -----
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate the RAG pipeline on the synthetic benchmark.")
    p.add_argument("--benchmark", default=str(DEFAULT_BENCHMARK))
    p.add_argument("--transcripts-dir", default=str(DEFAULT_TRANSCRIPTS))
    p.add_argument("--out-dir", default=str(DEFAULT_OUT))
    p.add_argument("--scope", choices=["corpus", "per-doc"], default="corpus")
    p.add_argument("--ks", default="1,3,5,10", help="comma-separated cut-offs for retrieval metrics")
    p.add_argument("--gen-k", type=int, default=4,
                   help="chunks passed to the LLM; 4 matches get_retriever(k=4) in the app")
    p.add_argument("--retrieval-only", action="store_true", help="skip generation and LLM-judged metrics")
    p.add_argument("--judge", default="ollama:qwen2.5:3b",
                   help="LLM judge as provider:model, e.g. ollama:qwen2.5:7b or mistral:mistral-large-latest")
    p.add_argument("--sample", type=int, default=0, help="evaluate only N evenly spaced questions")
    p.add_argument("--resume", action="store_true", help="continue from an earlier per_question.jsonl")
    return p.parse_args(argv)


if __name__ == "__main__":
    run_evaluation(parse_args())
