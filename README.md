# hrag-simple-demo

MVP didatico de **RAG hierarquico** em Python, baseado no relatorio
"RAG hierarquico" (deep research). O objetivo e mostrar a logica por
baixo do pano em poucos arquivos, sem frameworks pesados (LangChain,
LlamaIndex), e usando **Ollama** para geracao 100% local — sem APIs
pagas.

## O que esse projeto faz

1. Le arquivos `.md` e `.txt` em `data/raw`.
2. Quebra cada documento em **dois niveis**:
   - **pais**: secoes/blocos maiores (~2.4k chars, respeitando titulos
     Markdown);
   - **filhos**: trechos menores (~700 chars) com sobreposicao,
     amarrados ao seu pai por `parent_id`.
3. Gera **embeddings locais** com `sentence-transformers` e indexa
   pais e filhos.
4. Faz busca **hibrida**: vetorial densa + BM25 lexical, fundidas por
   **Reciprocal Rank Fusion (RRF)**, com agregacao final por pai.
5. (Opcional) Manda o contexto recuperado para o **Ollama** local e
   gera uma resposta em portugues, citando documento e secao.

## RAG plano vs RAG hierarquico (resumo)

- **RAG plano**: indexa um unico nivel de chunks. Simples e previsivel.
  Bom para FAQs curtas e bases pequenas.
- **RAG hierarquico**: indexa pelo menos dois niveis (pais e filhos).
  Recupera com filhos (precisao) e devolve o pai (contexto). Util em
  manuais, politicas, contratos e perguntas multi-hop, onde a estrutura
  do documento importa.

## Arquitetura

```mermaid
flowchart TD
    A[Documentos .md/.txt] --> B[Chunks pais]
    B --> C[Chunks filhos]
    B --> D[Indice vetorial de pais]
    C --> E[Indice vetorial de filhos]
    C --> F[Indice BM25]
    D --> G[Busca coarse]
    E --> H[Busca fine vetorial]
    F --> I[Busca lexical]
    H --> J[RRF]
    I --> J
    J --> K[Agregacao por pai]
    K --> L[Contexto recuperado]
    L --> M[Ollama local]
    M --> N[Resposta final]
```

## Estrutura do repositorio

```
hrag-simple-demo/
├─ README.md
├─ pyproject.toml
├─ .gitignore
├─ .env.example
├─ data/
│  ├─ raw/
│  │  └─ exemplo.md          # corpus de exemplo
│  └─ index/                 # gerado pelo index_corpus.py
├─ scripts/
│  ├─ index_corpus.py        # indexa o corpus
│  ├─ search.py              # busca sem chamar LLM
│  └─ answer.py              # busca + gera resposta com Ollama
├─ src/
│  └─ hrag/
│     ├─ __init__.py
│     ├─ config.py           # Settings com defaults
│     ├─ chunking.py         # quebra em pais/filhos
│     ├─ providers.py        # embeddings locais + Ollama
│     ├─ indexer.py          # indexa pais/filhos + BM25
│     └─ retrieval.py        # busca coarse->fine, RRF, agregacao
└─ tests/
   ├─ test_chunking.py
   └─ test_rrf.py
```

## Instalacao

### 1. Ambiente Python

```bash
git clone <seu-fork>/hrag-simple-demo.git
cd hrag-simple-demo
python -m venv .venv
source .venv/bin/activate         # Linux/macOS
# .venv\Scripts\activate          # Windows
pip install -e .[test]
```

> Na primeira execucao, o `sentence-transformers` baixa o modelo
> `all-MiniLM-L6-v2` (~80 MB). Isso e feito uma unica vez.

### 2. Ollama (geracao local)

Necessario apenas para `scripts/answer.py`. O `scripts/search.py`
funciona sem Ollama.

Instale o Ollama em <https://ollama.com/download> e em seguida:

```bash
ollama pull llama3.2
ollama serve
```

Em muitas distribuicoes, `ollama serve` ja e iniciado automaticamente
como servico apos a instalacao.

Voce pode trocar o modelo padrao por qualquer outro instalado
localmente, por exemplo:

```bash
export OLLAMA_MODEL=llama3.2     # padrao do projeto
# export OLLAMA_MODEL=llama3.1
# export OLLAMA_MODEL=gemma3
# export OLLAMA_MODEL=mistral
```

## Como usar

### Indexar o corpus

```bash
python scripts/index_corpus.py --raw-dir data/raw --index-dir data/index
```

Saida tipica:

```
[hrag] Gerando embeddings de 6 pais...
[hrag] Gerando embeddings de 14 filhos...
[hrag] Indice pronto em data/index (pais=6, filhos=14).
OK. Indice gerado em: data/index
```

### Buscar (sem gerar resposta — nao precisa do Ollama)

```bash
python scripts/search.py --query "Como funciona o RAG hierarquico?"
```

Exemplo de saida:

```json
{
  "query": "Como funciona o RAG hierarquico?",
  "parents": [
    {
      "doc_title": "exemplo",
      "section_title": "O que e",
      "aggregate_score": 0.0327,
      "snippets": [
        {
          "child_id": "exemplo-c00010",
          "rrf_score": 0.0166,
          "text": "RAG hierarquico organiza o corpus em mais de um nivel..."
        }
      ]
    }
  ]
}
```

### Gerar resposta com Ollama

```bash
python scripts/answer.py --query "Quando usar RAG hierarquico?"
```

Exemplo de saida:

```json
{
  "query": "Quando usar RAG hierarquico?",
  "model": "llama3.2",
  "answer": "RAG hierarquico vale a pena quando o corpus e estruturado, ...
            [exemplo - Quando usar].",
  "contexts": [
    {"doc_title": "exemplo", "section_title": "Quando usar", "aggregate_score": 0.05}
  ]
}
```

## Testes

```bash
pytest -q
```

Os testes cobrem o que importa no MVP:

- `test_chunking.py`: chunking respeita titulos, cria pais e filhos, e
  cada filho tem `parent_id` valido.
- `test_rrf.py`: a fusao RRF favorece itens encontrados em mais de um
  ranking.

## O que veio do PDF de referencia

- A ideia central de RAG hierarquico (parent-child / coarse-to-fine)
  com indexacao em dois niveis.
- O fluxo "busca densa + BM25 + RRF + agregacao por pai".
- O esquema de metadados (campos `parent_id`, `child_id`,
  `searchable_text` etc.) e o truque de embutir titulo do documento e
  da secao no texto usado para embedding.
- A estrutura de pastas e a divisao em modulos (`chunking`,
  `indexer`, `retrieval`, `providers`).

O que **nao** trouxemos do PDF, para manter o MVP simples:

- Provedor OpenAI para embeddings/geracao (substituido por
  `sentence-transformers` + Ollama).
- FAISS (substituido por NumPy puro; pode ser reativado via
  `pip install .[faiss]`).
- Cross-encoder reranker opcional.

## Proximos passos

- Adicionar reranker cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`)
  como etapa opcional antes da agregacao por pai.
- Trocar a busca em NumPy por FAISS quando o corpus crescer.
- Tentar embeddings multilingues mais fortes
  (`intfloat/multilingual-e5-base`).
- Avaliar com perguntas rotuladas (precision@k, recall@k) e medir o
  ganho do RAG hierarquico em relacao a um baseline plano.
- Adicionar suporte a `.pdf` na ingestao (via `pypdf` + heuristicas
  para titulos).

## Licenca

MIT.
