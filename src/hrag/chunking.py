"""Chunking hierarquico em dois niveis.

A ideia, descrita no PDF de referencia, e respeitar a estrutura natural
do documento (titulos Markdown) sempre que possivel:

    - "pais"  : pedacos grandes (ex.: secao inteira, ~2.4k chars)
    - "filhos": pedacos pequenos (ex.: ~700 chars) usados na recuperacao
                fina, mas amarrados ao seu pai por `parent_id`.

Cada no carrega tambem um campo `searchable_text`, que e o texto usado
para gerar embeddings/busca lexical. Ele incorpora titulo do documento e
da secao (sem alterar o `text` original que sera enviado ao LLM como
contexto).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

# Regex para titulos no estilo Markdown: "# ", "## ", "### " ...
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)


@dataclass
class ParentNode:
    parent_id: str
    doc_id: str
    doc_title: str
    section_title: str
    level: int
    text: str
    searchable_text: str
    metadata: dict


@dataclass
class ChildNode:
    child_id: str
    parent_id: str
    doc_id: str
    doc_title: str
    section_title: str
    text: str
    searchable_text: str
    metadata: dict


def slugify(value: str) -> str:
    """Converte um nome de arquivo em um id curto e seguro."""
    value = value.lower().strip()
    value = re.sub(r"[^a-z0-9\s-]", "", value)
    value = re.sub(r"[-\s]+", "-", value)
    return value or "doc"


def normalize_ws(text: str) -> str:
    """Limpeza minima de espacos e quebras consecutivas."""
    text = text.replace(" ", " ")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def read_text_documents(raw_dir: Path) -> list[tuple[str, str, str]]:
    """Le todos os .md/.txt da pasta raw_dir.

    Retorna lista de (doc_id, doc_title, texto).
    """
    raw_dir = Path(raw_dir)
    docs: list[tuple[str, str, str]] = []
    for path in sorted(raw_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".md", ".txt"}:
            continue
        text = path.read_text(encoding="utf-8")
        doc_id = slugify(path.stem)
        docs.append((doc_id, path.stem, text))
    if not docs:
        raise FileNotFoundError(
            f"Nenhum arquivo .md ou .txt encontrado em {raw_dir}"
        )
    return docs


def split_markdown_sections(text: str) -> list[dict]:
    """Quebra o texto em secoes a partir dos cabecalhos Markdown."""
    matches = list(HEADING_RE.finditer(text))
    if not matches:
        cleaned = normalize_ws(text)
        return [{"section_title": "Documento", "level": 1, "text": cleaned}]

    sections: list[dict] = []

    # Texto antes do primeiro heading vira "Introducao".
    if matches[0].start() > 0:
        preface = normalize_ws(text[: matches[0].start()])
        if preface:
            sections.append(
                {"section_title": "Introducao", "level": 1, "text": preface}
            )

    for i, match in enumerate(matches):
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        heading = match.group(2).strip()
        level = len(match.group(1))
        body = normalize_ws(text[start:end])
        if body:
            sections.append(
                {"section_title": heading, "level": level, "text": body}
            )

    if not sections:
        sections.append(
            {"section_title": "Documento", "level": 1, "text": normalize_ws(text)}
        )
    return sections


def split_with_overlap(
    text: str, target_chars: int, overlap_chars: int
) -> list[str]:
    """Quebra um texto longo em janelas com sobreposicao."""
    text = normalize_ws(text)
    if len(text) <= target_chars:
        return [text]

    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + target_chars, n)
        # Tenta quebrar em um espaco para nao cortar palavras no meio.
        if end < n:
            split_pos = text.rfind(" ", start, end)
            if split_pos > start + int(target_chars * 0.6):
                end = split_pos
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= n:
            break
        start = max(0, end - overlap_chars)
    return chunks


def build_hierarchy_for_doc(
    doc_id: str,
    doc_title: str,
    text: str,
    parent_chunk_chars: int,
    child_chunk_chars: int,
    child_overlap_chars: int,
) -> tuple[list[ParentNode], list[ChildNode]]:
    """Constroi os nos pai/filho de um unico documento."""
    parents: list[ParentNode] = []
    children: list[ChildNode] = []
    parent_counter = 0
    child_counter = 0

    for section in split_markdown_sections(text):
        section_title = section["section_title"]
        level = section["level"]

        # 1) Pais: respeitam a secao, mas podem ser quebrados se muito longos.
        parent_windows = split_with_overlap(
            section["text"], parent_chunk_chars, child_overlap_chars
        )
        for parent_text in parent_windows:
            parent_counter += 1
            parent_id = f"{doc_id}-p{parent_counter:04d}"
            searchable_parent = f"{doc_title}\n{section_title}\n{parent_text}"
            parents.append(
                ParentNode(
                    parent_id=parent_id,
                    doc_id=doc_id,
                    doc_title=doc_title,
                    section_title=section_title,
                    level=level,
                    text=parent_text,
                    searchable_text=searchable_parent,
                    metadata={
                        "doc_id": doc_id,
                        "doc_title": doc_title,
                        "section_title": section_title,
                        "level": level,
                    },
                )
            )

            # 2) Filhos: cada pai e quebrado em pedacos menores.
            child_windows = split_with_overlap(
                parent_text, child_chunk_chars, child_overlap_chars
            )
            for child_text in child_windows:
                child_counter += 1
                child_id = f"{doc_id}-c{child_counter:05d}"
                searchable_child = f"{doc_title}\n{section_title}\n{child_text}"
                children.append(
                    ChildNode(
                        child_id=child_id,
                        parent_id=parent_id,
                        doc_id=doc_id,
                        doc_title=doc_title,
                        section_title=section_title,
                        text=child_text,
                        searchable_text=searchable_child,
                        metadata={
                            "doc_id": doc_id,
                            "doc_title": doc_title,
                            "section_title": section_title,
                            "parent_id": parent_id,
                        },
                    )
                )

    return parents, children


def as_jsonable(records: Iterable[ParentNode | ChildNode]) -> list[dict]:
    """Converte dataclasses para uma lista de dicionarios serializaveis."""
    return [asdict(r) for r in records]
