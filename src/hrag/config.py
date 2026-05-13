"""Configuracoes centrais do projeto.

Os valores aqui podem ser sobrescritos por variaveis de ambiente para
facilitar uso em diferentes maquinas. Tudo bem simples: um unico
dataclass com defaults razoaveis para um MVP.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Settings:
    # ----- Diretorios -----
    raw_dir: Path = field(default_factory=lambda: Path("data/raw"))
    index_dir: Path = field(default_factory=lambda: Path("data/index"))

    # ----- Embeddings (sempre locais neste MVP) -----
    # Modelo padrao do sentence-transformers. Pode ser trocado por outro
    # multilingue, por exemplo "intfloat/multilingual-e5-small".
    embedding_model: str = field(
        default_factory=lambda: os.getenv(
            "HRAG_EMBED_MODEL",
            "sentence-transformers/all-MiniLM-L6-v2",
        )
    )

    # ----- Geracao com Ollama -----
    ollama_model: str = field(
        default_factory=lambda: os.getenv("OLLAMA_MODEL", "llama3.2")
    )
    ollama_base_url: str = field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )

    # ----- Chunking hierarquico -----
    parent_chunk_chars: int = 2400   # tamanho alvo do "pai" (secao maior)
    child_chunk_chars: int = 700     # tamanho alvo do "filho" (trecho fino)
    child_overlap_chars: int = 120   # sobreposicao entre filhos

    # ----- Recuperacao -----
    top_k_parent_candidates: int = 6   # busca coarse nos pais
    top_k_dense_children: int = 30     # candidatos densos nos filhos
    top_k_sparse_children: int = 20    # candidatos lexicais nos filhos
    top_k_children_final: int = 8      # filhos depois da fusao
    top_k_context_parents: int = 3     # pais usados como contexto final

    # Limite de caracteres do contexto enviado ao LLM (para nao estourar).
    max_generation_context_chars: int = 6000

    @classmethod
    def from_overrides(cls, **overrides) -> "Settings":
        """Cria uma Settings combinando defaults com overrides."""
        base = cls()
        for key, value in overrides.items():
            if value is None:
                continue
            if key in {"raw_dir", "index_dir"} and not isinstance(value, Path):
                value = Path(value)
            setattr(base, key, value)
        return base
