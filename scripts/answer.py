"""CLI: busca + geracao com Ollama local.

Uso:
    python scripts/answer.py --query "Quando usar RAG hierarquico?"

Variaveis de ambiente uteis:
    OLLAMA_MODEL     -> modelo a usar (default: llama3.2)
    OLLAMA_BASE_URL  -> URL base (default: http://localhost:11434)
    HRAG_EMBED_MODEL -> modelo de embeddings local
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hrag.config import Settings  # noqa: E402
from hrag.providers import generate_with_ollama  # noqa: E402
from hrag.retrieval import build_answer_prompt, search  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Faz busca hierarquica e gera resposta com Ollama."
    )
    parser.add_argument("--query", required=True)
    parser.add_argument("--index-dir", default="data/index")
    parser.add_argument("--embedding-model", default=None)
    parser.add_argument(
        "--model",
        default=None,
        help="Modelo do Ollama (default: variavel OLLAMA_MODEL ou 'llama3.2').",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="URL base da API do Ollama (default: http://localhost:11434).",
    )
    args = parser.parse_args()

    settings = Settings.from_overrides(
        index_dir=args.index_dir,
        embedding_model=args.embedding_model,
        ollama_model=args.model,
        ollama_base_url=args.base_url,
    )

    # 1) recuperacao hierarquica
    result = search(args.query, settings)

    # 2) montagem do prompt e chamada ao Ollama
    system_prompt, user_prompt = build_answer_prompt(
        args.query, result.prompt_context
    )
    answer = generate_with_ollama(
        prompt=user_prompt,
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        system_prompt=system_prompt,
    )

    payload = {
        "query": result.query,
        "model": settings.ollama_model,
        "answer": answer,
        "contexts": [
            {
                "doc_title": p["doc_title"],
                "section_title": p["section_title"],
                "aggregate_score": round(p["aggregate_score"], 6),
            }
            for p in result.parent_hits
        ],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
