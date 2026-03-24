from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.rag import answer_with_citations


def run_eval(dataset_path: Path, k: int) -> dict:
    rows = []
    with dataset_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    total = len(rows)
    if total == 0:
        raise ValueError("Dataset is empty.")

    citation_hits = 0
    for row in rows:
        answer, citations = answer_with_citations(row["question"], k=k)
        _ = answer
        expected_sources = set(row.get("expected_sources", []))
        got_sources = {c["source"] for c in citations}
        if expected_sources.intersection(got_sources):
            citation_hits += 1

    return {
        "total": total,
        "citation_hit_count": citation_hits,
        "citation_hit_rate": round(citation_hits / total, 4),
        "k": k,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Simple RAG citation evaluation.")
    parser.add_argument("--dataset", required=True, help="Path to qa.jsonl dataset.")
    parser.add_argument("--k", type=int, default=4, help="Top-k retrieval.")
    args = parser.parse_args()

    result = run_eval(Path(args.dataset), args.k)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
