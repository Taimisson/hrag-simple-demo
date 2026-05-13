"""CLI: indexa todos os .md/.txt de uma pasta para HRAG.

Uso:
    python scripts/index_corpus.py --raw-dir data/raw --index-dir data/index
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Permite rodar 'python scripts/index_corpus.py' sem instalar o pacote.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hrag.config import Settings  # noqa: E402
from hrag.indexer import build_index  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Indexa um corpus para RAG hierarquico."
    )
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--index-dir", default="data/index")
    parser.add_argument(
        "--embedding-model",
        default=None,
        help="Modelo do sentence-transformers. Default vem de HRAG_EMBED_MODEL "
        "ou sentence-transformers/all-MiniLM-L6-v2.",
    )
    args = parser.parse_args()

    settings = Settings.from_overrides(
        raw_dir=args.raw_dir,
        index_dir=args.index_dir,
        embedding_model=args.embedding_model,
    )
    build_index(settings)
    print(f"OK. Indice gerado em: {settings.index_dir}")


if __name__ == "__main__":
    main()
