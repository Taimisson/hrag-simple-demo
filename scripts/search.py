"""CLI: busca hierarquica sem chamar LLM.

Uso:
    python scripts/search.py --query "Como funciona o RAG hierarquico?"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hrag.config import Settings  # noqa: E402
from hrag.retrieval import search  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Consulta o indice HRAG sem gerar resposta."
    )
    parser.add_argument("--query", required=True)
    parser.add_argument("--index-dir", default="data/index")
    parser.add_argument("--embedding-model", default=None)
    args = parser.parse_args()

    settings = Settings.from_overrides(
        index_dir=args.index_dir, embedding_model=args.embedding_model
    )
    result = search(args.query, settings)

    payload = {
        "query": result.query,
        "parents": [
            {
                "doc_title": p["doc_title"],
                "section_title": p["section_title"],
                "aggregate_score": round(p["aggregate_score"], 6),
                "snippets": [
                    {
                        "child_id": s["child_id"],
                        "rrf_score": round(s["rrf_score"], 6),
                        "text": s["text"][:240],
                    }
                    for s in p["snippets"][:3]
                ],
            }
            for p in result.parent_hits
        ],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
