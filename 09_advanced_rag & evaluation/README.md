# Module 9: Advanced RAG & Evaluation

This module takes Retrieval-Augmented Generation to production-grade quality. While basic RAG works for simple scenarios, real-world data often suffers from noise, out-of-vocabulary terms (error codes/IDs), context window bloat, and subtle hallucinations. Here you will master advanced retrieval architectures and automated evaluation metrics.

## 📝 Contents

### Advanced Retrieval Techniques
- **`01_contextual_compression.py`**: Using LLMs to extract and compress only the query-relevant parts of retrieved documents, reducing context bloat and improving answer precision.
- **`02_reranking.py`**: Two-stage retrieval pipelines where a fast vector search retrieves top candidate chunks, and an LLM-based reranker scores and sorts them.
- **`03_hybrid_search.py`**: Ensemble retrieval fusing sparse keyword search (BM25) with dense vector embeddings to handle both semantic meaning and exact technical terms/IDs.
- **`04_parent_document_retriever.py`**: Embedding small child chunks for high-granularity similarity matching while returning full parent documents for complete context.

### Automated Evaluation (RAG Triad)
- **`05_rag_evaluation_triad.py`**: LLM-as-a-judge system measuring:
  1. *Context Relevance* (Was retrieved context pertinent?)
  2. *Groundedness / Faithfulness* (Is the answer free of hallucinations?)
  3. *Answer Relevance* (Does the answer directly address the user query?)

## 🏋️ Exercises

- **`Exercises/01_Advanced_Legal_RAG.py`**: Build a hybrid contract compliance assistant that handles exact clause queries and provides citation-backed legal answers.

## 🚀 Key Takeaways
1. **Hybrid Search is Essential**: Pure vector search struggles with exact numbers, code identifiers, and acronyms; BM25 complements dense vector similarity.
2. **Compress Before Synthesis**: Passing noisy irrelevant paragraphs causes LLMs to lose focus (the "Lost in the Middle" problem).
3. **Automate Evaluation**: Continuous evaluation via the RAG Triad helps catch hallucinations before they reach production users.
