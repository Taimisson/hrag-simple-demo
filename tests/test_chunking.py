"""Testes minimos do chunking hierarquico."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hrag.chunking import (  # noqa: E402
    build_hierarchy_for_doc,
    split_markdown_sections,
)


def test_split_markdown_sections_respects_headings():
    text = "# Titulo\n\nIntro.\n\n## Subsecao\n\nTexto B."
    sections = split_markdown_sections(text)
    titles = [s["section_title"] for s in sections]
    assert "Titulo" in titles
    assert "Subsecao" in titles


def test_build_hierarchy_creates_parents_and_children():
    text = "# Guia\n\n" + ("palavra " * 800)
    parents, children = build_hierarchy_for_doc(
        doc_id="guia",
        doc_title="Guia",
        text=text,
        parent_chunk_chars=500,
        child_chunk_chars=200,
        child_overlap_chars=50,
    )
    assert parents, "esperava ao menos um pai"
    assert children, "esperava ao menos um filho"


def test_each_child_has_valid_parent_id():
    text = "# Titulo\n\n" + ("abc " * 600) + "\n\n## Outra\n\n" + ("def " * 600)
    parents, children = build_hierarchy_for_doc(
        doc_id="t",
        doc_title="Teste",
        text=text,
        parent_chunk_chars=400,
        child_chunk_chars=150,
        child_overlap_chars=30,
    )
    parent_ids = {p.parent_id for p in parents}
    for child in children:
        assert child.parent_id in parent_ids
        assert child.searchable_text.startswith("Teste")
