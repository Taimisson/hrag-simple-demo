"""Pacote hrag: MVP didatico de RAG hierarquico.

Este pacote implementa, de forma minima e legivel, a ideia central do
relatorio "RAG hierarquico": organizar o corpus em dois niveis (pais e
filhos), recuperar combinando busca densa + BM25 com fusao por RRF e,
opcionalmente, gerar uma resposta usando um LLM local via Ollama.
"""

__all__ = ["__version__"]

__version__ = "0.1.0"
