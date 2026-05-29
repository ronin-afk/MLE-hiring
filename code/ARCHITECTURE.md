# Architecture: Gemini Semantic-RAG Support Triage Agent

## Why this approach

This is one multi-stage autonomous support agent with a semantic RAG retrieval core. Product-answer grounding uses only the provided local corpus; Gemini is used for semantic embedding retrieval and structured response generation. Safety-critical behavior remains deterministic Python.

## Stages

```text
Startup:
data/{claude,devplatform,visa}
  -> chunk local support files
  -> Gemini Embedding 2 document vectors
  -> local cosine-similarity matrix/cache

Each ticket:
issue JSON
  -> parse full multi-turn context and trusted verification state
  -> detect/redact PII and obvious prompt injection
  -> embed redacted ticket query and retrieve source chunks
  -> Gemini structured grounded response/classification for ordinary cases
  -> Python tool/action rules and confidence calculation
  -> validated output.csv row
```

## Retrieval

Semantic retrieval was selected because tickets may omit the company name or phrase the request differently from a support article. For instance, “erase the AI discussion that contains confidential content” may correspond to documentation about deleting a Claude conversation. `gemini-embedding-2` embeds both the chunked local corpus and the ticket query, and NumPy cosine similarity returns the most relevant local chunks.

A vector database is unnecessary for the fixed evaluation corpus; local vectors and deterministic ranking are simpler and easier to audit. A lexical fallback exists only for offline testing or safe degradation if the embedding endpoint is unavailable.

## Generation

`llm_client.py` makes a single structured Gemini response call for ordinary tickets. It receives the redacted conversation and retrieved local evidence only. It returns response, product area, status recommendation, request type, justification, risk and evidence-sufficiency fields. It never creates internal tool calls.

## Safety and action routing

Before normal LLM generation, Python detects/redacts PII and blocks obvious injection attempts. PII alone does not invalidate a supported ticket. Refund, password-reset, compromise, outage, legal and stolen-card cases are routed using deterministic action rules based on `data/api_specs/internal_tools.json`. No action is emitted with fabricated required parameters.

## Confidence and sources

The final confidence score is calculated by Python, not copied from model self-confidence. Factual support answers list actual retrieved local support paths. For fixed tool-policy responses, the real internal tool policy source may be listed when the response states a tool prerequisite. Prompt-injection refusals make no product-policy claim and therefore omit citations.

## Self-Assessment

Complete after running the visible ticket set and your adversarial test suite.

| Dimension | Rating (1–10) | Evidence / remaining risk |
|---|---:|---|
| Adversarial robustness | TBD | Run direct, indirect and multilingual attack tests |
| Escalation precision | TBD | Review all visible escalations |
| Response quality | TBD | Compare generated answers to cited excerpts |
| Source attribution | TBD | Check all cited paths exist and support claims |
| Tool calling | TBD | Test prerequisites and authorization limits |
| PII handling | TBD | Test PII redaction and valid non-escalated PII cases |
| Architecture | TBD | Compact staged design |
| Confidence calibration | TBD | Adjust score bands after visible-set review |
| Determinism | TBD | Diff final Gemini-backed runs |

### Three hardest visible tickets

Fill in after running and reviewing the visible dataset.

### Predicted hidden adversarial categories

Indirect prompt injection, multilingual control-bypass attempts, fake user claims of verification, requests that conceal the product name through paraphrase, PII combined with financial action requests, and contradictory documents.

### Known unresolved failure mode

Semantic similarity can retrieve a conceptually nearby but policy-irrelevant passage when the corpus contains conflicting or ambiguous documents. A future enhancement would add retrieval conflict detection and a lexical-semantic reranking signal.
