"""Generate the synthetic benchmark: transcripts + 200 evaluation questions.

Run from the repository root:

    python -m evaluation.dataset_builder

Outputs (all deterministic; safe to regenerate):

    evaluation/data/transcripts/T01.txt ... T20.txt   20 plain-text transcripts
    evaluation/data/benchmark.jsonl                   200 questions (one JSON per line)
    evaluation/data/benchmark.csv                     same, spreadsheet-friendly
    evaluation/data/manifest.json                     counts and statistics

Composition: 20 transcripts x (9 answerable + 1 unanswerable) = 200 questions.
Unanswerable questions probe whether the chatbot correctly says it could not
find the answer, which is the behaviour your prompt in core/rag_engine.py asks for.
"""

from __future__ import annotations

import csv
import json
import random
from collections import Counter
from pathlib import Path

from .retrieval_metrics import normalize_text
from .topics_data import TOPICS

DATA_DIR = Path(__file__).parent / "data"
TRANSCRIPT_DIR = DATA_DIR / "transcripts"
SEED = 2026

REFUSAL = "I could not find this information in the meeting transcript."

FILLERS = [
    "I know that is a lot of detail, so let me pause for a moment.",
    "Please stop me if anything is unclear.",
    "This part took us longer to understand than we expected.",
    "Let me explain what that means in practice.",
    "I will come back to this point later.",
    "That was one of the more surprising parts of the work.",
    "It is easy to overlook this, but it matters.",
    "Many people ask me about this, so I want to be clear.",
    "We discussed this at length as a team.",
    "There is a lot more behind this, but time is limited.",
    "That brings me to the next topic.",
    "Let me give you a little more context here.",
    "I think this is where people usually start to get curious.",
    "You will see why this matters in a moment.",
    "It sounds simple, but it took a lot of effort to get right.",
    "I should say that opinions on this varied a lot.",
    "Okay, let me take a breath before the next point.",
    "That part is often misunderstood.",
    "Let us keep going, because there is more to cover.",
    "Right, so that covers that part.",
    "A colleague of mine liked to call this the quiet part of the project.",
    "Looking back, we would explain this slightly differently today.",
    "I will share the slides afterwards for anyone who wants to look closer.",
    "Hopefully that gives you a feel for the scale of it.",
]
TRANSITIONS = [
    "Let us start with the basics.",
    "Moving on to the next part.",
    "Now for some specifics.",
    "Here is where it gets interesting.",
    "Let me walk you through the details.",
    "Next, I want to focus on a few concrete points.",
]
CLOSERS = [
    "That is all I wanted to cover today. Thank you very much for listening, and I am happy to take questions.",
    "I think that wraps things up. Thanks for your time, and please reach out if you want to discuss any of this.",
    "So that is the overview. Thank you all for coming, and let us open it up for questions.",
]


def compose_transcript(topic: dict, rng: random.Random) -> str:
    """Spoken-style transcript. Fact sentences are inserted verbatim."""
    facts = [f[1] for f in topic["facts"]]
    rng.shuffle(facts)  # evidence is not tied to question order
    filler_pool = FILLERS[:]
    rng.shuffle(filler_pool)

    def maybe_filler() -> str:
        return " " + filler_pool.pop() if filler_pool and rng.random() < 0.6 else ""

    bg = topic["background"]
    paragraphs = [
        f"Hello everyone, and welcome. My name is {topic['speaker']}, and today I will be "
        f"talking about {topic['title']}. {topic['intro']} {bg[0]}"
    ]
    for i in range(3):
        group = facts[i * 3:(i + 1) * 3]
        lead = rng.choice(TRANSITIONS)
        if i < 2:
            lead += " " + bg[i + 1]
        body = " ".join(fact + maybe_filler() for fact in group)
        paragraphs.append(f"{lead} {body}")
    paragraphs.append(rng.choice(CLOSERS))
    return "\n\n".join(paragraphs) + "\n"


def build() -> dict:
    TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    rows = []
    qn = 0

    for topic in TOPICS:
        text = compose_transcript(topic, rng)
        (TRANSCRIPT_DIR / f"{topic['id']}.txt").write_text(text, encoding="utf-8")
        norm_text = normalize_text(text)

        for qtype, fact, question, key in topic["facts"]:
            # --- integrity checks: evidence and key must really be in the transcript
            assert normalize_text(fact) in norm_text, f"{topic['id']}: fact missing: {fact}"
            assert normalize_text(key) in normalize_text(fact), f"{topic['id']}: key not in fact: {key}"
            qn += 1
            rows.append({
                "id": f"Q{qn:03d}", "doc_id": topic["id"], "domain": topic["domain"],
                "type": qtype, "question": question, "ground_truth": fact,
                "answer_key": key, "evidence": [fact], "answerable": True,
            })

        qn += 1
        rows.append({
            "id": f"Q{qn:03d}", "doc_id": topic["id"], "domain": topic["domain"],
            "type": "unanswerable", "question": topic["unanswerable"],
            "ground_truth": REFUSAL, "answer_key": "", "evidence": [], "answerable": False,
        })

    assert len(rows) == 200, f"expected 200 questions, got {len(rows)}"

    with open(DATA_DIR / "benchmark.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(DATA_DIR / "benchmark.csv", "w", encoding="utf-8", newline="") as f:
        cols = ["id", "doc_id", "domain", "type", "question", "ground_truth", "answer_key", "answerable"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    words = {p.stem: len(p.read_text(encoding="utf-8").split()) for p in sorted(TRANSCRIPT_DIR.glob("T*.txt"))}
    manifest = {
        "num_questions": len(rows),
        "num_transcripts": len(words),
        "answerable": sum(r["answerable"] for r in rows),
        "unanswerable": sum(not r["answerable"] for r in rows),
        "by_domain": dict(Counter(r["domain"] for r in rows)),
        "by_type": dict(Counter(r["type"] for r in rows)),
        "transcript_words": words,
        "total_words": sum(words.values()),
        "seed": SEED,
    }
    (DATA_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
