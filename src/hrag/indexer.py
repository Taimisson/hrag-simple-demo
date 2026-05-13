"""Indexacao do corpus.

Para manter o MVP simples, salvamos:

    - parents.jsonl / children.jsonl   -> metadados (inspecionaveis a olho)
    - parent_vectors.npy / child_vectors.npy -> embeddings (NumPy)
    - meta.json                        -> info do indice

A busca vetorial e feita por produto interno em NumPy puro (vetores ja
normalizados = similaridade cosseno). Se voce instalar `faiss-cpu` no
futuro, da para trocar facilmente.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .chunking import as_jsonable, build_hierarchy_for_doc, read_text_documents
from .config import Settings
from .providers import LocalEmbedder


def simple_tokenize(text: str) -> list[str]:
    """Tokenizador simples para BM25 (lowercase, split por espacos)."""
    return [t.lower() for t in text.replace("\n", " ").split() if t.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def build_index(settings: Settings) -> None:
    """Pipeline completo de indexacao: chunking -> embeddings -> BM25."""
    settings.index_dir.mkdir(parents=True, exist_ok=True)

    docs = read_text_documents(settings.raw_dir)

    parents = []
    children = []
    for doc_id, doc_title, text in docs:
        p_nodes, c_nodes = build_hierarchy_for_doc(
            doc_id=doc_id,
            doc_title=doc_title,
            text=text,
            parent_chunk_chars=settings.parent_chunk_chars,
            child_chunk_chars=settings.child_chunk_chars,
            child_overlap_chars=settings.child_overlap_chars,
        )
        parents.extend(p_nodes)
        children.extend(c_nodes)

    write_jsonl(settings.index_dir / "parents.jsonl", as_jsonable(parents))
    write_jsonl(settings.index_dir / "children.jsonl", as_jsonable(children))

    # Embeddings locais
    embedder = LocalEmbedder(model_name=settings.embedding_model)
    print(f"[hrag] Gerando embeddings de {len(parents)} pais...")
    parent_vecs = embedder.embed_texts([p.searchable_text for p in parents])
    print(f"[hrag] Gerando embeddings de {len(children)} filhos...")
    child_vecs = embedder.embed_texts([c.searchable_text for c in children])

    np.save(settings.index_dir / "parent_vectors.npy", parent_vecs)
    np.save(settings.index_dir / "child_vectors.npy", child_vecs)

    meta = {
        "embedding_model": settings.embedding_model,
        "embedding_dim": int(parent_vecs.shape[1]),
        "n_parents": len(parents),
        "n_children": len(children),
        "parent_chunk_chars": settings.parent_chunk_chars,
        "child_chunk_chars": settings.child_chunk_chars,
        "child_overlap_chars": settings.child_overlap_chars,
    }
    (settings.index_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # BM25 nao precisa ser persistido: reconstruimos rapido a partir dos
    # children.jsonl ao carregar o indice.
    print(
        f"[hrag] Indice pronto em {settings.index_dir} "
        f"(pais={len(parents)}, filhos={len(children)})."
    )


def load_index(index_dir: Path) -> dict:
    """Carrega o indice em memoria para a etapa de busca."""
    index_dir = Path(index_dir)
    parents = read_jsonl(index_dir / "parents.jsonl")
    children = read_jsonl(index_dir / "children.jsonl")
    parent_vectors = np.load(index_dir / "parent_vectors.npy")
    child_vectors = np.load(index_dir / "child_vectors.npy")

    tokenized_children = [
        simple_tokenize(item["searchable_text"]) for item in children
    ]
    bm25 = BM25Okapi(tokenized_children)

    parent_by_id = {p["parent_id"]: p for p in parents}
    child_by_id = {c["child_id"]: c for c in children}
    children_by_parent: dict[str, list[dict]] = {}
    for child in children:
        children_by_parent.setdefault(child["parent_id"], []).append(child)

    return {
        "parents": parents,
        "children": children,
        "parent_vectors": parent_vectors,
        "child_vectors": child_vectors,
        "bm25": bm25,
        "parent_by_id": parent_by_id,
        "child_by_id": child_by_id,
        "children_by_parent": children_by_parent,
    }
