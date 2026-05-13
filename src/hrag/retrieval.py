"""Pipeline de recuperacao hierarquica.

Fluxo:

    1. Busca COARSE nos pais (top-k via embeddings).
    2. Busca FINE nos filhos:
        a) densa (embeddings)
        b) lexical (BM25)
       Ambas sao filtradas pelos pais aceitos no passo 1.
    3. Fusao com Reciprocal Rank Fusion (RRF).
    4. Agregacao: somamos scores dos melhores filhos por pai.
    5. Montagem do contexto final que sera enviado ao LLM.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .config import Settings
from .indexer import load_index, simple_tokenize
from .providers import LocalEmbedder


@dataclass
class SearchResult:
    query: str
    parent_hits: list[dict]
    child_hits: list[dict]
    prompt_context: str


# ----------------------------------------------------------------------
# Utilidades de busca vetorial em NumPy puro
# ----------------------------------------------------------------------
def _topk_dot(matrix: np.ndarray, query: np.ndarray, k: int) -> list[tuple[int, float]]:
    """Retorna os top-k indices por produto interno."""
    if matrix.size == 0:
        return []
    scores = matrix @ query  # vetores normalizados -> cosseno
    k = min(k, scores.shape[0])
    # argpartition + ordenacao final do topo: mais barato que sort completo
    idxs = np.argpartition(-scores, k - 1)[:k]
    idxs = idxs[np.argsort(-scores[idxs])]
    return [(int(i), float(scores[i])) for i in idxs]


# ----------------------------------------------------------------------
# Reciprocal Rank Fusion
# ----------------------------------------------------------------------
def reciprocal_rank_fusion(
    rankings: list[list[str]], k: int = 60
) -> dict[str, float]:
    """Fusao por RRF: itens encontrados em mais de um ranking sobem mais.

    score(item) = sum_i  1 / (k + rank_i(item))
    """
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item_id in enumerate(ranking, start=1):
            scores[item_id] += 1.0 / (k + rank)
    return dict(scores)


# ----------------------------------------------------------------------
# Etapas internas
# ----------------------------------------------------------------------
def _coarse_parents(state: dict, query_vec: np.ndarray, settings: Settings) -> set[str]:
    """Etapa coarse: top-k pais por similaridade de embedding."""
    hits = _topk_dot(
        state["parent_vectors"], query_vec, settings.top_k_parent_candidates
    )
    return {state["parents"][i]["parent_id"] for i, _ in hits}


def _dense_children(
    state: dict,
    query_vec: np.ndarray,
    accepted_parents: set[str],
    settings: Settings,
) -> list[tuple[str, float]]:
    """Busca densa nos filhos, preferindo filhos dos pais aceitos."""
    # Pegamos um topo grande para depois filtrar/expandir.
    pool_size = max(settings.top_k_dense_children * 4, 60)
    hits = _topk_dot(state["child_vectors"], query_vec, pool_size)

    primary: list[tuple[str, float]] = []
    fallback: list[tuple[str, float]] = []
    for idx, score in hits:
        child = state["children"][idx]
        item = (child["child_id"], score)
        if not accepted_parents or child["parent_id"] in accepted_parents:
            primary.append(item)
        else:
            fallback.append(item)

    primary = primary[: settings.top_k_dense_children]
    if len(primary) < settings.top_k_children_final:
        # Fallback evita ficar sem candidatos quando o coarse foi muito
        # restritivo demais.
        primary.extend(fallback[: settings.top_k_dense_children - len(primary)])
    return primary


def _sparse_children(
    state: dict,
    query: str,
    accepted_parents: set[str],
    settings: Settings,
) -> list[tuple[str, float]]:
    """Busca lexical via BM25 nos filhos, com mesmo filtro por pai."""
    tokenized = simple_tokenize(query)
    if not tokenized:
        return []
    raw_scores = state["bm25"].get_scores(tokenized)
    ranked_idxs = np.argsort(raw_scores)[::-1]

    out: list[tuple[str, float]] = []
    for idx in ranked_idxs:
        score = float(raw_scores[int(idx)])
        if score <= 0:
            break
        child = state["children"][int(idx)]
        if accepted_parents and child["parent_id"] not in accepted_parents:
            continue
        out.append((child["child_id"], score))
        if len(out) >= settings.top_k_sparse_children:
            break
    return out


def _build_prompt_context(
    parent_hits: list[dict], settings: Settings
) -> str:
    """Concatena os pais selecionados em um bloco de contexto legivel."""
    blocks = []
    total = 0
    for i, parent in enumerate(parent_hits, start=1):
        header = (
            f"[Contexto {i}] Documento: {parent['doc_title']} | "
            f"Secao: {parent['section_title']}"
        )
        snippets = "\n".join(
            f"- Trecho: {snip['text'][:280].strip()}"
            for snip in parent.get("snippets", [])[:3]
        )
        block = f"{header}\n{parent['text']}\n\nTrechos mais relevantes:\n{snippets}".strip()
        if total + len(block) > settings.max_generation_context_chars:
            break
        blocks.append(block)
        total += len(block)
    return "\n\n".join(blocks)


# ----------------------------------------------------------------------
# Funcao principal
# ----------------------------------------------------------------------
def search(query: str, settings: Settings) -> SearchResult:
    """Roda o pipeline hierarquico completo, sem chamar LLM."""
    state = load_index(settings.index_dir)
    embedder = LocalEmbedder(model_name=settings.embedding_model)
    query_vec = embedder.embed_query(query)

    # 1) coarse nos pais
    accepted = _coarse_parents(state, query_vec, settings)

    # 2) fine nos filhos (denso + esparso)
    dense = _dense_children(state, query_vec, accepted, settings)
    sparse = _sparse_children(state, query, accepted, settings)

    # 3) fusao por RRF
    fused = reciprocal_rank_fusion(
        [[cid for cid, _ in dense], [cid for cid, _ in sparse]]
    )
    dense_map = dict(dense)
    sparse_map = dict(sparse)

    child_hits = []
    for cid, score in sorted(fused.items(), key=lambda kv: kv[1], reverse=True):
        child = state["child_by_id"][cid]
        child_hits.append(
            {
                **child,
                "rrf_score": score,
                "dense_score": dense_map.get(cid, 0.0),
                "sparse_score": sparse_map.get(cid, 0.0),
            }
        )
    child_hits = child_hits[: settings.top_k_children_final]

    # 4) agregacao: somamos os scores dos melhores filhos para cada pai
    parent_scores: dict[str, float] = defaultdict(float)
    for hit in child_hits:
        parent_scores[hit["parent_id"]] += hit["rrf_score"]

    parent_hits: list[dict] = []
    for pid, score in sorted(
        parent_scores.items(), key=lambda kv: kv[1], reverse=True
    ):
        parent = state["parent_by_id"][pid]
        snippets = [h for h in child_hits if h["parent_id"] == pid]
        parent_hits.append(
            {
                **parent,
                "aggregate_score": score,
                "snippets": snippets,
            }
        )
    parent_hits = parent_hits[: settings.top_k_context_parents]

    prompt_context = _build_prompt_context(parent_hits, settings)
    return SearchResult(
        query=query,
        parent_hits=parent_hits,
        child_hits=child_hits,
        prompt_context=prompt_context,
    )


# Prompt enviado ao Ollama. Pedimos respostas fieis, em portugues, e com
# citacao do documento/secao quando possivel.
SYSTEM_PROMPT = (
    "Voce e um assistente que responde apenas com base no CONTEXTO fornecido.\n"
    "Regras obrigatorias:\n"
    "1. Responda em portugues.\n"
    "2. Use SOMENTE informacoes presentes no contexto. Nao invente.\n"
    "3. Se o contexto nao for suficiente para responder, diga isso "
    "explicitamente em uma frase.\n"
    "4. Quando citar fatos, mencione o documento e a secao entre colchetes "
    "no formato [Documento - Secao]."
)


def build_answer_prompt(query: str, context: str) -> tuple[str, str]:
    """Monta (system_prompt, user_prompt) para enviar ao Ollama."""
    user_prompt = (
        f"Pergunta:\n{query}\n\n"
        f"CONTEXTO RECUPERADO:\n{context}\n\n"
        "Produza uma resposta objetiva, estruturada e fiel ao contexto."
    )
    return SYSTEM_PROMPT, user_prompt
