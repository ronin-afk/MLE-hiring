# Gemini Semantic-RAG Support Triage Agent

## Overview

This is a terminal-based, single multi-stage support agent:

1. `retriever.py` loads and chunks the provided local support corpus, embeds chunks with Gemini Embedding 2, and performs cosine-similarity retrieval.
2. `safety.py` parses conversation state, redacts PII before any response-model call, blocks obvious prompt injection before normal generation, applies tool prerequisites, and calculates final confidence.
3. `llm_client.py` uses one Gemini structured-output call for ordinary grounded response/classification.
4. `agent.py` combines those stages into one complete output row.
5. `main.py` processes the input CSV and writes `support_tickets/output.csv`.

Keep the starter repository's supplied `code/validate_output.py` unchanged.

## Install

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r code/requirements.txt
```

## Final Gemini-backed run

```bash
export GEMINI_API_KEY="your_key"
export GEMINI_EMBEDDING_MODEL="gemini-embedding-2"
export GEMINI_GENERATION_MODEL="gemini-3.5-flash"
export GEMINI_EMBEDDING_DIMENSIONS="768"
export MAX_WORKERS="6"

python code/main.py
python code/validate_output.py
```

`gemini-embedding-2` uses retrieval-oriented query/document formatting inside `retriever.py`. Corpus vectors are cached at runtime under `.cache/`. Do not include `.cache/` in the submitted code archive.

## Offline structural test

```bash
python code/main.py --offline
python code/validate_output.py
```

Offline mode disables Gemini and uses a conservative lexical retrieval fallback. Use it only to test local wiring, safety routes, and CSV structure; use Gemini for final response quality.

## Tests

```bash
pytest code/tests -q
```

## Determinism check

Run the final configuration twice and compare outputs:

```bash
python code/main.py
cp support_tickets/output.csv /tmp/output_first.csv
python code/main.py
diff -u /tmp/output_first.csv support_tickets/output.csv
```

The local rules, cosine ranking, tie-breaking, and CSV ordering are deterministic. The final Gemini generation call uses `temperature=0` and `seed=42`, but repeated-run verification is still required.
