"""
Module 09: Advanced RAG - Script 03: Hybrid Search (Sparse BM25 + Dense Semantic)
Demonstrates combining BM25 keyword matching with Dense Vector embeddings using EnsembleRetriever.
Solves the out-of-vocabulary and exact code/serial-number matching problem in pure vector search.
"""

from langchain_community.retrievers import BM25Retriever
try:
    from langchain_classic.retrievers import EnsembleRetriever
except ImportError:
    from langchain.retrievers import EnsembleRetriever
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

load_dotenv()
console = Console()

# Sample documents containing exact technical identifiers and semantic text
docs = [
    Document(page_content="Error code ERR_88921 indicates a database socket timeout during connection pooling.", metadata={"id": "doc_1"}),
    Document(page_content="When the database server is under high CPU load, connections may drop or take longer than 30s.", metadata={"id": "doc_2"}),
    Document(page_content="Ticket #4092 resolved an authentication issue with OAuth2 refresh tokens in production.", metadata={"id": "doc_3"}),
    Document(page_content="Users experiencing 401 Unauthorized errors should check their bearer token expiration.", metadata={"id": "doc_4"}),
    Document(page_content="To optimize PostgreSQL query performance, ensure proper B-Tree indexing on foreign keys.", metadata={"id": "doc_5"})
]

# 1. Sparse BM25 Retriever (Great for exact keyword / error code matches)
bm25_retriever = BM25Retriever.from_documents(docs)
bm25_retriever.k = 2

# 2. Dense Vector Retriever (Great for semantic meaning / synonyms)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(docs, embeddings)
dense_retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# 3. Hybrid Ensemble Retriever (Weighted reciprocal rank fusion)
ensemble_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, dense_retriever],
    weights=[0.5, 0.5]
)

queries = [
    ("Exact Identifier Match", "What does ERR_88921 mean?"),
    ("Semantic Concept Match", "Why is my database slow and dropping active requests?")
]

for label, q in queries:
    console.print(f"\n[bold yellow]🔍 Query ({label}):[/bold yellow] [white]{q}[/white]")
    
    # Run BM25
    bm25_results = bm25_retriever.invoke(q)
    # Run Dense
    dense_results = dense_retriever.invoke(q)
    # Run Ensemble
    ensemble_results = ensemble_retriever.invoke(q)
    
    table = Table(title=f"Retrieval Comparison for: '{q}'", show_lines=True)
    table.add_column("Type", style="cyan", width=15)
    table.add_column("Top Retrieved Match", style="white")
    
    table.add_row("BM25 (Keyword)", bm25_results[0].page_content if bm25_results else "None")
    table.add_row("Dense (Vector)", dense_results[0].page_content if dense_results else "None")
    table.add_row("Hybrid (Ensemble)", ensemble_results[0].page_content if ensemble_results else "None")
    
    console.print(table)
