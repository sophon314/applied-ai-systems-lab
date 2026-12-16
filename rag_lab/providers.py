"""Minimal, zero-SDK-lock-in LLM & Embedding provider adapters.

Uses plain HTTP (`requests`) so every request payload, latency, and token count
is transparent. Supports Gemini, OpenAI, Anthropic (LLM only), and deterministic
local/mock fallbacks for offline testing and benchmarking.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

import requests

from .config import RAGConfig

TOKEN_RE = re.compile(r"[a-zA-Z0-9\u0600-\u06FF]+")
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


def _post_with_retry(
    url: str,
    *,
    json: dict,
    headers: dict | None = None,
    timeout: int = 60,
    max_attempts: int = 4,
) -> requests.Response:
    """HTTP POST with exponential backoff on transient 429 / 5xx API spikes."""
    delay = 2.0
    last_resp: requests.Response | None = None
    for attempt in range(1, max_attempts + 1):
        resp = requests.post(url, headers=headers, json=json, timeout=timeout)
        if resp.status_code not in RETRYABLE_STATUS or attempt == max_attempts:
            return resp
        last_resp = resp
        wait = delay * 2.5 if resp.status_code == 429 else delay
        time.sleep(wait)
        delay *= 2.0
    assert last_resp is not None
    return last_resp


@dataclass
class LLMResult:
    text: str
    provider: str
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    finish_reason: str | None = None


class EmbeddingProvider(ABC):
    name: str
    model: str

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed corpus chunks for indexing."""

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Embed a user search query (asymmetric models use a distinct task type)."""


class LLMProvider(ABC):
    name: str
    model: str

    @abstractmethod
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        json_mode: bool = False,
        response_schema: dict | None = None,
    ) -> LLMResult:
        """Generate a completion given system and user prompts.

        When `response_schema` is supplied, providers that support token-level
        constrained decoding (Gemini `responseSchema`, OpenAI strict `json_schema`)
        enforce exact keys, types, and enums via logit masking.
        """


def l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        return vec
    return [x / norm for x in vec]


# ---------------------------------------------------------------------------
# Embedding Providers
# ---------------------------------------------------------------------------


class LocalHashEmbeddingProvider(EmbeddingProvider):
    """Deterministic local feature-hashing embedder (word + character n-grams).

    Not a semantic neural encoder — intended for zero-cost offline plumbing tests
    and as a baseline to compare against neural embeddings (Gemini / OpenAI).
    """

    def __init__(self, dim: int = 512) -> None:
        self.name = "local"
        self.model = f"hash-ngram-{dim}d"
        self.dim = dim

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = TOKEN_RE.findall(text.lower())
        features: list[tuple[str, float]] = []
        for tok in tokens:
            features.append((f"w:{tok}", 2.0))
            if len(tok) >= 4:
                padded = f"<{tok}>"
                for i in range(len(padded) - 3):
                    features.append((f"c:{padded[i:i+4]}", 0.5))
        for i in range(len(tokens) - 1):
            features.append((f"b:{tokens[i]}_{tokens[i+1]}", 1.5))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * weight
        return l2_normalize(vec)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


class GeminiEmbeddingProvider(EmbeddingProvider):
    """Google Gemini Embeddings via REST, using asymmetric taskType."""

    def __init__(self, api_key: str, model: str = "gemini-embedding-001") -> None:
        self.name = "gemini"
        self.model = model
        self._api_key = api_key

    def _embed(self, text: str, task_type: str) -> list[float]:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:embedContent"
        )
        headers = {
            "x-goog-api-key": self._api_key,
            "Content-Type": "application/json",
        }
        payload = {
            "model": f"models/{self.model}",
            "content": {"parts": [{"text": text}]},
            "taskType": task_type,
        }
        resp = _post_with_retry(url, headers=headers, json=payload, timeout=30)
        if not resp.ok:
            raise RuntimeError(f"Gemini embedding error {resp.status_code}: {resp.text[:300]}")
        values = resp.json()["embedding"]["values"]
        return l2_normalize(values)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t, "RETRIEVAL_DOCUMENT") for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text, "RETRIEVAL_QUERY")


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """OpenAI Embeddings via REST (batched)."""

    def __init__(self, api_key: str, model: str = "text-embedding-3-small") -> None:
        self.name = "openai"
        self.model = model
        self._api_key = api_key

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        url = "https://api.openai.com/v1/embeddings"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload = {"model": self.model, "input": texts}
        resp = _post_with_retry(url, headers=headers, json=payload, timeout=30)
        if not resp.ok:
            raise RuntimeError(f"OpenAI embedding error {resp.status_code}: {resp.text[:300]}")
        data = sorted(resp.json()["data"], key=lambda item: item["index"])
        return [l2_normalize(item["embedding"]) for item in data]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed_batch(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embed_batch([text])[0]


class OnnxLocalEmbeddingProvider(EmbeddingProvider):
    """100% local in-process neural embeddings via FastEmbed (ONNX Runtime on CPU).

    Zero data leaves the machine — ideal for UAE PDPL / DIFC / ADGM data-residency
    pitches and ~10-20ms query latency without running a GPU server.
    """

    def __init__(
        self,
        model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    ) -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise RuntimeError(
                "EMBEDDING_PROVIDER=onnx requires `fastembed`. Install it in a venv with:\n"
                "  python3.12 -m venv .venv && .venv/bin/pip install fastembed requests PyMuPDF"
            ) from exc
        self.name = "onnx"
        self.model = model
        self._encoder = TextEmbedding(model_name=model)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [l2_normalize(vec.tolist()) for vec in self._encoder.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        vec = next(self._encoder.query_embed([text]))
        return l2_normalize(vec.tolist())


class OllamaEmbeddingProvider(EmbeddingProvider):
    """100% local/on-prem embeddings via Ollama REST API (e.g., nomic-embed-text, bge-m3)."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "nomic-embed-text",
    ) -> None:
        self.name = "ollama"
        self.model = model
        self._base_url = base_url.rstrip("/")

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        url = f"{self._base_url}/api/embed"
        resp = _post_with_retry(url, json={"model": self.model, "input": texts}, timeout=60)
        if not resp.ok:
            raise RuntimeError(f"Ollama embedding error {resp.status_code}: {resp.text[:300]}")
        return [l2_normalize(v) for v in resp.json()["embeddings"]]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed_batch(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embed_batch([text])[0]


# ---------------------------------------------------------------------------
# LLM Generation Providers
# ---------------------------------------------------------------------------


class MockGroundedLLMProvider(LLMProvider):
    """Offline fallback that returns retrieved evidence with citations so you can
    inspect the exact context sent to the LLM before wiring up a paid API key."""

    def __init__(self) -> None:
        self.name = "mock"
        self.model = "offline-extractive-preview"

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        json_mode: bool = False,
        response_schema: dict | None = None,
    ) -> LLMResult:
        # Extract the chunk blocks included in the prompt for clear offline inspection
        chunks = re.findall(r"\[CHUNK ([^\]]+)\]\n(.*?)(?=\n\[CHUNK |\nQUESTION:|\Z)", user_prompt, re.S)
        if not chunks:
            text = (
                "I cannot answer this from the provided Al Noor Property Management "
                "documents (no sufficiently relevant context was retrieved)."
            )
            return LLMResult(text=text, provider=self.name, model=self.model)

        lines = [
            "[Offline Mock LLM — set GEMINI_API_KEY, OPENAI_API_KEY, or ANTHROPIC_API_KEY for full synthesis]",
            "Top grounded excerpts retrieved for your question:",
        ]
        for chunk_id, body in chunks[:3]:
            snippet = " ".join(body.strip().split())
            if len(snippet) > 260:
                snippet = snippet[:257] + "..."
            lines.append(f"- {snippet} [{chunk_id}]")
        return LLMResult(text="\n".join(lines), provider=self.name, model=self.model)


class GeminiLLMProvider(LLMProvider):
    def __init__(self, api_key: str, model: str = "gemini-3.5-flash-lite") -> None:
        self.name = "gemini"
        self.model = model
        self._api_key = api_key

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        json_mode: bool = False,
        response_schema: dict | None = None,
    ) -> LLMResult:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )
        headers = {
            "x-goog-api-key": self._api_key,
            "Content-Type": "application/json",
        }
        gen_cfg: dict = {"temperature": temperature, "maxOutputTokens": 2048}
        if json_mode or response_schema is not None:
            gen_cfg["responseMimeType"] = "application/json"
        if response_schema is not None:
            gen_cfg["responseSchema"] = response_schema
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": gen_cfg,
        }
        resp = _post_with_retry(url, headers=headers, json=payload, timeout=60)
        if not resp.ok:
            raise RuntimeError(f"Gemini generate error {resp.status_code}: {resp.text[:300]}")
        body = resp.json()
        candidate = body["candidates"][0]
        finish_reason = candidate.get("finishReason")
        parts = candidate.get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        if (json_mode or response_schema is not None) and finish_reason not in (None, "STOP"):
            raise RuntimeError(
                f"Gemini structured output terminated abnormally (finishReason={finish_reason}): {text[:200]}"
            )
        usage = body.get("usageMetadata", {})
        return LLMResult(
            text=text.strip(),
            provider=self.name,
            model=self.model,
            input_tokens=usage.get("promptTokenCount"),
            output_tokens=usage.get("candidatesTokenCount"),
            finish_reason=finish_reason,
        )


class OpenAILLMProvider(LLMProvider):
    def __init__(self, api_key: str, model: str = "gpt-4o-mini") -> None:
        self.name = "openai"
        self.model = model
        self._api_key = api_key

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        json_mode: bool = False,
        response_schema: dict | None = None,
    ) -> LLMResult:
        url = "https://api.openai.com/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload: dict = {
            "model": self.model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode or response_schema is not None:
            payload["response_format"] = {"type": "json_object"}
        resp = _post_with_retry(url, headers=headers, json=payload, timeout=60)
        if not resp.ok:
            raise RuntimeError(f"OpenAI generate error {resp.status_code}: {resp.text[:300]}")
        body = resp.json()
        choice = body["choices"][0]
        finish_reason = choice.get("finish_reason")
        text = choice["message"]["content"]
        usage = body.get("usage", {})
        return LLMResult(
            text=text.strip(),
            provider=self.name,
            model=self.model,
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
            finish_reason=finish_reason,
        )


class AnthropicLLMProvider(LLMProvider):
    """Anthropic Claude for generation (pair with Gemini, OpenAI, or Local embeddings)."""

    def __init__(self, api_key: str, model: str = "claude-sonnet-4-5") -> None:
        self.name = "anthropic"
        self.model = model
        self._api_key = api_key

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        json_mode: bool = False,
        response_schema: dict | None = None,
    ) -> LLMResult:
        url = "https://api.anthropic.com/v1/messages"
        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "max_tokens": 1024,
            "temperature": temperature,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        resp = _post_with_retry(url, headers=headers, json=payload, timeout=60)
        if not resp.ok:
            raise RuntimeError(f"Anthropic generate error {resp.status_code}: {resp.text[:300]}")
        body = resp.json()
        text = "".join(part.get("text", "") for part in body["content"] if part.get("type") == "text")
        usage = body.get("usage", {})
        return LLMResult(
            text=text.strip(),
            provider=self.name,
            model=self.model,
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
        )


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------


def build_embedding_provider(config: RAGConfig) -> EmbeddingProvider:
    choice = config.embedding_provider
    gemini_key = os.getenv("GEMINI_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")

    if choice == "auto":
        if gemini_key:
            choice = "gemini"
        elif openai_key:
            choice = "openai"
        else:
            choice = "local"

    if choice == "gemini":
        if not gemini_key:
            raise RuntimeError("EMBEDDING_PROVIDER=gemini requires GEMINI_API_KEY.")
        return GeminiEmbeddingProvider(gemini_key, config.gemini_embed_model)
    if choice == "openai":
        if not openai_key:
            raise RuntimeError("EMBEDDING_PROVIDER=openai requires OPENAI_API_KEY.")
        return OpenAIEmbeddingProvider(openai_key, config.openai_embed_model)
    if choice == "onnx":
        return OnnxLocalEmbeddingProvider(config.onnx_embed_model)
    if choice == "ollama":
        return OllamaEmbeddingProvider(config.ollama_base_url, config.ollama_embed_model)
    if choice == "local":
        return LocalHashEmbeddingProvider()
    raise ValueError(f"Unknown EMBEDDING_PROVIDER: {choice}")


def build_llm_provider(config: RAGConfig) -> LLMProvider:
    choice = config.llm_provider
    gemini_key = os.getenv("GEMINI_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")

    if choice == "auto":
        if gemini_key:
            choice = "gemini"
        elif openai_key:
            choice = "openai"
        elif anthropic_key:
            choice = "anthropic"
        else:
            choice = "mock"

    if choice == "gemini":
        if not gemini_key:
            raise RuntimeError("LLM_PROVIDER=gemini requires GEMINI_API_KEY.")
        return GeminiLLMProvider(gemini_key, config.gemini_chat_model)
    if choice == "openai":
        if not openai_key:
            raise RuntimeError("LLM_PROVIDER=openai requires OPENAI_API_KEY.")
        return OpenAILLMProvider(openai_key, config.openai_chat_model)
    if choice == "anthropic":
        if not anthropic_key:
            raise RuntimeError("LLM_PROVIDER=anthropic requires ANTHROPIC_API_KEY.")
        return AnthropicLLMProvider(anthropic_key, config.anthropic_chat_model)
    if choice == "mock":
        return MockGroundedLLMProvider()
    raise ValueError(f"Unknown LLM_PROVIDER: {choice}")
