# Module 6: Embeddings & Vector Databases

This module explores how to convert text into numerical representations (embeddings) and store/retrieve them efficiently using vector databases. This is the core engine for semantic search in Retrieval-Augmented Generation (RAG) applications.

## 📝 Contents

### 1. Text Embeddings
- **`01_create_embeddings.py`**: Demonstrates how to initialize an embedding model and create embeddings from text.
- **`02_compare_embeddings.py`**: Compares the mathematical distance (similarity) between different text embeddings.

### 2. Vector Databases (Chroma)
- **`03_chroma_basic.py`**: Setting up and interacting with ChromaDB, an open-source vector store.
- **`04_similarity_scores.py`**: Retrieving documents and examining the similarity scores returned by the vector store.
- **`06_persistent_vectordb.py`**: Saving and loading a Chroma vector database from disk to persist data across sessions.

### 3. Advanced Retrieval
- **`05_document_qa_system.py`**: A foundational Question & Answering system built on top of the vector database.
- **`07_mmr_retrieval.py`**: Using Maximum Marginal Relevance (MMR) to retrieve documents that are both relevant to the query and diverse from each other.

## 🚀 Getting Started

1. **Install Dependencies**: Make sure you have `chromadb` and `langchain-huggingface` (or the respective embedding provider) installed.
   ```bash
   pip install chromadb langchain-huggingface
   ```

2. **Run the Examples**: Navigate through the scripts sequentially to understand embeddings and vector stores:
   ```bash
   python 01_create_embeddings.py
   ```
