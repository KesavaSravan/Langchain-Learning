# Module 7: Retrieval-Augmented Generation (RAG)

This module brings together document loading, text splitting, embeddings, and vector databases to build complete Retrieval-Augmented Generation (RAG) systems. RAG enhances the capabilities of LLMs by grounding their responses in external, customized data.

## 📝 Contents

### Basic to Advanced RAG
- **`01_basic_rag.py`**: A complete, end-to-end RAG pipeline demonstrating the fundamental retrieval and generation process.
- **`02_rag_with_sources.py`**: Enhances the basic RAG setup by returning the source documents used to generate the answer, providing transparency.
- **`03_conversational_rag.py`**: Integrates conversation history (memory) with RAG, allowing for follow-up questions and interactive chatting with documents.

### Query Enhancement and Filtering
- **`04_query_transformation.py`**: Rewrites or transforms the user's query before retrieval to improve search accuracy and handle poorly phrased questions.
- **`05_multi_query_rag.py`**: Uses an LLM to generate multiple variations of a user query, retrieving a broader set of relevant documents.
- **`06_filtered_rag.py`**: Applies metadata filtering to the vector store retrieval step, ensuring only documents meeting specific criteria are considered.

## 🚀 Getting Started

Ensure you have completed the previous modules, as RAG relies heavily on loaders, splitters, and vector stores. Run the scripts sequentially to understand the evolution from simple to complex RAG systems.
