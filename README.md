# Engineering Spec & Datasheet RAG Assistant

A retrieval-augmented generation (RAG) assistant for technical PDFs, manuals,
and datasheets. It returns grounded answers with exact source citations —
document, section, and page where available — instead of asking an LLM to
answer from memory.

Built as original proof of work while completing IBM's **RAG and Agentic AI
Professional Certificate**, applying advanced retrieval ideas from the course:
section-aware chunking, metadata filtering, and MMR re-ranking.

![Gradio UI showing a grounded 20 A answer with source and section citations](docs/assets/gradio-ui.png)

## Why this is not a tutorial clone

- **Metadata filtering** by source document and exact section, so a question
  can be restricted to one datasheet or one ratings table.
- **Section-aware chunking:** headings are preserved as metadata, making
  citations precise enough to verify against the original document.
- **MMR re-ranking:** Maximum Marginal Relevance balances relevance with
  diversity, avoiding four near-identical retrieved passages.
- **Grounded extractive answers:** the default answerer quotes retrieved
  sentences with citations. No API key, no invented specifications.
- **Retrieval tests:** a pytest suite checks that sample engineering questions
  retrieve the correct document and section.
- **Swappable vector store:** exact in-memory search for tests and demos, plus
  an optional persistent ChromaDB adapter using HNSW cosine search.

## Architecture

```mermaid
flowchart LR
    A[PDFs / manuals / datasheets] --> B[Page-aware loader]
    B --> C[Section-aware chunker]
    C --> D[Embeddings]
    D --> E[(Vector store)]
    Q[User question] --> F[Embed query]
    F --> G[Metadata filter]
    G --> E
    E --> H[MMR re-ranking]
    H --> I[Grounded answer]
    I --> J[Exact citations]
```

More detail: [docs/architecture.md](docs/architecture.md)

## Quick start

```bash
git clone https://github.com/Kenechukwu-Muanya/eng-spec-rag.git
cd eng-spec-rag
python -m venv .venv
source .venv/bin/activate
pip install -e .

eng-spec-rag "What is the peak output current and for how long?"
```

Example output:

```text
Indexed 8 chunks.

Peak output current is 20 A for up to 10 seconds. [motor-controller-datasheet.md — Electrical Ratings]
```

Filter by document or section:

```bash
eng-spec-rag "What supply voltage is required?" \
  --source pressure-sensor-manual.md

eng-spec-rag "When does it shut down?" --section "Thermal Limits"
```

Use your own documents:

```bash
pip install -e '.[pdf]'
eng-spec-rag "What is the maximum operating temperature?" --docs ./my-manuals
```

## Gradio UI

```bash
pip install -e '.[ui]'
python app.py
```

The UI exposes the question plus optional source and section filters.

## Tests

```bash
pip install -e '.[dev]'
pytest -q
ruff check .
```

The tests verify retrieval accuracy on sample engineering questions, metadata
filtering, section filtering, and citation formatting.

## Project layout

```text
src/eng_spec_rag/
  assistant.py     grounded QA and citations
  chunking.py      section-aware chunking
  embeddings.py    deterministic local embedder
  ingest.py        text and page-aware PDF loading
  store.py         exact vector search + MMR
  chroma_store.py  optional persistent ChromaDB adapter
  cli.py           command-line interface
data/sample_docs/  original sample datasheet and manual
tests/             retrieval accuracy tests
app.py             Gradio interface
```

## Roadmap

- [ ] Semantic embedding model option (sentence-transformers)
- [ ] Multi-query retrieval with query rewriting
- [ ] Parent-document retrieval for long manuals
- [ ] Optional LLM answer synthesis constrained to cited context
- [ ] Evaluation set with recall@k reporting

## Author

**Kenechukwu Muanya (Kaycee)** — building applied RAG and agentic AI systems.
IBM RAG and Agentic AI Professional Certificate, in progress.

## License

MIT
