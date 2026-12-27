# Architecture

```mermaid
flowchart LR
    A[PDFs / manuals / datasheets] --> B[Page-aware loader]
    B --> C[Section-aware chunker]
    C --> D[Embeddings]
    D --> E[(Vector store)]
    Q[User question] --> F[Embed query]
    F --> G[Metadata filter<br/>source / section]
    G --> E
    E --> H[MMR re-ranking<br/>relevance + diversity]
    H --> I[Grounded extractive answer]
    I --> J[Exact citations<br/>source · section · page]
```

## Design choices

- **Section-aware chunking:** headings become metadata, so citations name the
  exact datasheet section rather than only the file.
- **Metadata filtering before ranking:** source and section filters narrow the
  search space, the same idea as a self-query retriever's structured filter.
- **MMR re-ranking:** Maximum Marginal Relevance balances relevance against
  redundancy, so the top results are not four copies of the same passage.
- **Extractive answers by default:** the offline answerer quotes retrieved
  sentences. An LLM can be added later, constrained to the same cited context.
- **Swappable store:** an exact in-memory store powers tests and the demo; a
  ChromaDB adapter is included for persistent collections and HNSW search.
- **No API key required:** a deterministic local hashing embedder keeps the
  project reproducible. Production deployments should swap in a semantic
  embedding model behind the same interface.
