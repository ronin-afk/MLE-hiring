#!/usr/bin/env python3
"""Terminal entry point: read support_tickets.csv and generate output.csv."""
from __future__ import annotations

import argparse
import csv
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from agent import SupportAgent

FIELDS = [
    "issue", "subject", "company", "response", "product_area", "status",
    "request_type", "justification", "confidence_score", "source_documents",
    "risk_level", "pii_detected", "language", "actions_taken",
]


def _normalise_input(row: dict[str, str]) -> dict[str, str]:
    values = {str(key).strip().lower(): (value or "") for key, value in row.items()}
    return {
        "issue": values.get("issue", ""),
        "subject": values.get("subject", ""),
        "company": values.get("company", ""),
    }


def run(repo_root: Path, input_path: Path, output_path: Path, workers: int) -> None:
    agent = SupportAgent(repo_root)
    with input_path.open("r", encoding="utf-8-sig", newline="") as handle:
        input_rows = [_normalise_input(row) for row in csv.DictReader(handle)]

    results: dict[int, dict[str, str]] = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {executor.submit(agent.process_ticket, row): (index, row) for index, row in enumerate(input_rows)}
        for future in as_completed(futures):
            index, row = futures[future]
            try:
                results[index] = future.result()
            except Exception:
                results[index] = agent.fail_safe(row)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for index in range(len(input_rows)):
            writer.writerow(results[index])


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Run the Gemini semantic-RAG support triage agent.")
    parser.add_argument("--input", type=Path, default=root / "support_tickets" / "support_tickets.csv")
    parser.add_argument("--output", type=Path, default=root / "support_tickets" / "output.csv")
    parser.add_argument("--offline", action="store_true", help="Disable Gemini API calls for structural/local-rule testing.")
    parser.add_argument("--workers", type=int, default=int(os.getenv("MAX_WORKERS", "6")))
    args = parser.parse_args()
    if args.offline:
        os.environ["USE_LLM"] = "false"
        os.environ["USE_EMBEDDINGS"] = "false"
    online = bool(os.getenv("GEMINI_API_KEY")) and not args.offline
    run(root, args.input, args.output, args.workers if online else 1)
    print(f"Wrote predictions to {args.output}")


if __name__ == "__main__":
    main()