# Manual do Produto

## Introducao

Este documento descreve um produto ficticio chamado "Helio". Ele serve
apenas como corpus de exemplo para testar o pipeline de RAG hierarquico.
O Helio e composto por modulos de instalacao, configuracao e operacao.

## Instalacao

Para instalar o Helio, voce precisa de Python 3.10+ e do gerenciador de
pacotes `pip`. Os passos abaixo descrevem a instalacao em ambiente local.

1. Crie um ambiente virtual com `python -m venv .venv`.
2. Ative o ambiente: `source .venv/bin/activate` no Linux/macOS ou
   `.venv\Scripts\activate` no Windows.
3. Instale as dependencias com `pip install -e .`.

A instalacao tambem exige que o servico Ollama esteja rodando localmente
em `http://localhost:11434`, caso voce queira usar o modo de geracao de
respostas. Sem o Ollama, ainda e possivel usar apenas o pipeline de
busca hierarquica.

## Configuracao

A variavel de ambiente `APP_MODE` controla o comportamento do Helio.
Os valores aceitos sao:

- `dev`: ativa logs detalhados e recarregamento automatico.
- `prod`: desabilita logs verbosos e ativa cache agressivo.
- `safe`: modo seguro, que ignora plugins externos.

Para ativar o modo seguro, exporte `APP_MODE=safe` antes de iniciar o
servico. Esse modo e recomendado quando voce esta avaliando plugins
desconhecidos ou rodando em ambiente compartilhado.

## Operacao

Apos instalado e configurado, o Helio expoe uma CLI com tres comandos:

- `helio index`: indexa documentos a partir de uma pasta.
- `helio search`: busca trechos relevantes para uma pergunta.
- `helio answer`: gera resposta usando contexto recuperado.

Os comandos `search` e `answer` aceitam o parametro `--top-k` para
ajustar quantos trechos sao retornados. O valor padrao e 5.

# RAG Hierarquico em Resumo

## O que e

RAG hierarquico organiza o corpus em mais de um nivel de granularidade.
Por exemplo, documentos sao divididos em secoes (nos pais), e cada secao
e dividida em trechos menores (nos filhos). A busca usa os filhos para
ganhar precisao, mas devolve o pai para preservar contexto.

## Quando usar

Vale a pena quando o corpus tem estrutura clara (manuais, politicas,
contratos), quando as perguntas exigem evidencia localizada com moldura
contextual, e quando as perguntas sao multi-hop. Para FAQs curtas ou
documentos pequenos e homogeneos, um RAG plano e mais simples e
geralmente suficiente.

## Recuperacao hibrida

A recuperacao combina busca densa (embeddings) e busca lexical (BM25).
Os resultados sao fundidos com Reciprocal Rank Fusion (RRF), que
favorece itens encontrados em mais de um ranking. Em seguida, agregamos
os melhores filhos por pai para escolher o contexto final.
