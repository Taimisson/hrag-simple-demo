"""Provedores de embeddings e geracao usados pelo MVP.

- `LocalEmbedder`: embeddings locais via sentence-transformers.
- `generate_with_ollama`: chamada HTTP simples ao Ollama local.

Nao usamos APIs pagas (OpenAI/Anthropic) neste projeto.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import requests


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """Normaliza linhas para que produto interno = similaridade cosseno."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12
    return matrix / norms


@dataclass
class LocalEmbedder:
    """Wrapper minimo em torno do sentence-transformers."""

    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"

    def __post_init__(self) -> None:
        # Import lazy: a biblioteca so e carregada quando realmente usada.
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(self.model_name)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        arr = self._model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return arr.astype("float32")

    def embed_query(self, text: str) -> np.ndarray:
        arr = self._model.encode(
            [text],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return arr.astype("float32")[0]


def generate_with_ollama(
    prompt: str,
    model: str = "llama3.2",
    base_url: str = "http://localhost:11434",
    system_prompt: str | None = None,
    timeout: int = 180,
) -> str:
    """Chama o endpoint local /api/generate do Ollama (stream=False).

    Espera que o Ollama esteja rodando localmente. Caso contrario, lanca
    uma excecao explicativa.
    """
    full_prompt = (
        prompt if not system_prompt else f"{system_prompt}\n\n{prompt}"
    )
    url = f"{base_url.rstrip('/')}/api/generate"
    try:
        response = requests.post(
            url,
            json={"model": model, "prompt": full_prompt, "stream": False},
            timeout=timeout,
        )
    except requests.exceptions.ConnectionError as exc:
        raise RuntimeError(
            "Nao consegui falar com o Ollama em "
            f"{url}. Verifique se ele esta rodando ('ollama serve') "
            "e se o modelo foi baixado ('ollama pull <modelo>')."
        ) from exc

    response.raise_for_status()
    data = response.json()
    return (data.get("response") or "").strip()
