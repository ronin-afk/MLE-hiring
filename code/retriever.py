"""Gemini embedding retrieval over the bundled local support corpus."""
from __future__ import annotations

import hashlib
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

SUPPORT_DOMAINS = ("claude", "devplatform", "visa")
SUPPORTED_SUFFIXES = {".md", ".txt", ".html", ".htm"}
TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_'-]*", re.IGNORECASE)


@dataclass(frozen=True)
class Chunk:
    source_path: str
    title: str
    domain: str
    content: str
    chunk_id: int


@dataclass(frozen=True)
class SearchHit:
    source_path: str
    content: str
    domain: str
    score: float
    chunk_id: int


class Embedder(Protocol):
    enabled: bool
    model: str

    def embed_documents(self, chunks: Sequence[Chunk]) -> np.ndarray: ...
    def embed_query(self, query: str) -> np.ndarray: ...


def _normalise(vector_or_matrix: np.ndarray) -> np.ndarray:
    values = np.asarray(vector_or_matrix, dtype=np.float32)
    if values.ndim == 1:
        norm = float(np.linalg.norm(values)) or 1.0
        return values / norm
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return values / norms


def _clean(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _chunk_text(text: str, max_chars: int = 1200, overlap: int = 120) -> list[str]:
    clean = _clean(text)
    if not clean:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", clean)
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        candidate = f"{current} {sentence}".strip()
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            chunks.append(current)
        current = sentence
        while len(current) > max_chars:
            chunks.append(current[:max_chars])
            current = current[max_chars - overlap :]
    if current:
        chunks.append(current)
    return chunks


def load_support_chunks(repo_root: Path) -> list[Chunk]:
    """Load only customer-facing support documentation, not API tool definitions."""
    result: list[Chunk] = []
    for domain in SUPPORT_DOMAINS:
        directory = repo_root / "data" / domain
        if not directory.exists():
            continue
        for path in sorted(directory.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
                continue
            content = path.read_text(encoding="utf-8", errors="ignore")
            relative_path = path.relative_to(repo_root).as_posix()
            title = path.stem.replace("-", " ").replace("_", " ")
            for index, chunk in enumerate(_chunk_text(content)):
                result.append(Chunk(relative_path, title, domain, chunk, index))
    return result


class GeminiEmbedder:
    """Gemini semantic embeddings using retrieval-style document/query prompts."""

    def __init__(self) -> None:
        self.model = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2")
        self.output_dimensionality = int(os.getenv("GEMINI_EMBEDDING_DIMENSIONS", "768"))
        self.enabled = bool(os.getenv("GEMINI_API_KEY")) and os.getenv(
            "USE_EMBEDDINGS", "true"
        ).lower() not in {"0", "false", "no"}
        self.client = None
        if self.enabled:
            from google import genai
            self.client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    def _embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not self.client:
            raise RuntimeError("Gemini embedding client is not configured.")
        from google.genai import types

        # Gemini Embedding 2 returns separate vectors when provided Content objects.
        contents = [
            types.Content(parts=[types.Part.from_text(text=text)])
            for text in texts
        ]
        result = self.client.models.embed_content(
            model=self.model,
            contents=contents,
            config=types.EmbedContentConfig(
                output_dimensionality=self.output_dimensionality
            ),
        )
        return _normalise(np.asarray([item.values for item in result.embeddings], dtype=np.float32))

    def embed_documents(self, chunks: Sequence[Chunk]) -> np.ndarray:
        texts = [
            f"title: {chunk.title} | text: {chunk.content}"
            for chunk in chunks
        ]
        batch_size = int(os.getenv("GEMINI_EMBEDDING_BATCH_SIZE", "64"))
        vectors = []
        for start in range(0, len(texts), batch_size):
            vectors.append(self._embed_texts(texts[start : start + batch_size]))
        return np.vstack(vectors) if vectors else np.empty((0, self.output_dimensionality), dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self._embed_texts([f"task: question answering | query: {query}"])[0]


class LexicalFallback:
    """Offline fallback for tests or API failure; final configured run uses Gemini embeddings."""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self.chunks = list(chunks)

    def search(self, query: str, top_k: int) -> list[SearchHit]:
        terms = Counter(token.lower() for token in TOKEN_RE.findall(query))
        ranked: list[tuple[float, Chunk]] = []
        for chunk in self.chunks:
            words = Counter(token.lower() for token in TOKEN_RE.findall(chunk.content + " " + chunk.title))
            score = float(sum(words.get(term, 0) for term in terms))
            if score > 0:
                ranked.append((score, chunk))
        ranked.sort(key=lambda item: (-item[0], item[1].source_path, item[1].chunk_id))
        return [
            SearchHit(chunk.source_path, chunk.content, chunk.domain, score, chunk.chunk_id)
            for score, chunk in ranked[:top_k]
        ]


class SemanticRetriever:
    """Semantic retrieval with deterministic ordering and real local source paths."""

    def __init__(
        self,
        repo_root: Path,
        embedder: Embedder | None = None,
        use_cache: bool = True,
    ) -> None:
        self.repo_root = repo_root
        self.chunks = load_support_chunks(repo_root)
        self.embedder = embedder or GeminiEmbedder()
        self.use_cache = use_cache
        self.fallback = LexicalFallback(self.chunks)
        self.matrix: np.ndarray | None = None
        if getattr(self.embedder, "enabled", False):
            try:
                self.matrix = self._load_or_embed_documents()
            except Exception:
                self.matrix = None

    def _cache_file(self) -> Path:
        digest = hashlib.sha256(
            "\n".join(f"{c.source_path}|{c.chunk_id}|{c.content}" for c in self.chunks).encode()
        ).hexdigest()[:16]
        model = self.embedder.model.replace("/", "_")
        cache = self.repo_root / ".cache"
        cache.mkdir(parents=True, exist_ok=True)
        return cache / f"embeddings_{model}_{digest}.npz"

    def _load_or_embed_documents(self) -> np.ndarray:
        cache_file = self._cache_file()
        if self.use_cache and cache_file.exists():
            return np.load(cache_file)["matrix"]
        matrix = self.embedder.embed_documents(self.chunks)
        if self.use_cache:
            np.savez_compressed(cache_file, matrix=matrix)
        return matrix

    def search(self, query: str, top_k: int = 5) -> list[SearchHit]:
        if not self.chunks:
            return []
        if self.matrix is None:
            return self.fallback.search(query, top_k)

        try:
            query_vector = _normalise(self.embedder.embed_query(query))
            scores = self.matrix @ query_vector
        except Exception:
            return self.fallback.search(query, top_k)

        ranked = sorted(
            enumerate(scores.tolist()),
            key=lambda item: (-float(item[1]), self.chunks[item[0]].source_path, self.chunks[item[0]].chunk_id),
        )
        threshold = float(os.getenv("MIN_SEMANTIC_SCORE", "0.15"))
        results: list[SearchHit] = []
        source_counts: Counter[str] = Counter()
        for index, score in ranked:
            if len(results) >= top_k:
                break
            if float(score) < threshold:
                continue
            chunk = self.chunks[index]
            if source_counts[chunk.source_path] >= 2:
                continue
            results.append(
                SearchHit(chunk.source_path, chunk.content, chunk.domain, round(float(score), 6), chunk.chunk_id)
            )
            source_counts[chunk.source_path] += 1
        return results