"""
Module 09: Advanced RAG - Script 01: Contextual Compression
Demonstrates how to compress retrieved documents before passing them to the LLM.
This extracts only the query-relevant sentences, saving context window and reducing hallucinations.
"""

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
try:
    from langchain_classic.retrievers import ContextualCompressionRetriever
    from langchain_classic.retrievers.document_compressors import LLMChainExtractor
except ImportError:
    from langchain.retrievers import ContextualCompressionRetriever
    from langchain.retrievers.document_compressors import LLMChainExtractor
import os
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel

load_dotenv()
console = Console()

# 1. Sample documents with extraneous content
raw_docs = [
    Document(
        page_content="""
        LangChain is a popular open-source framework designed to build applications with LLMs.
        It was founded by Harrison Chase in October 2022.
        LangChain includes integrations with thousands of vector stores, cloud providers, and LLM APIs.
        The weather in San Francisco today is sunny and 68 degrees.
        Coffee is one of the most consumed beverages worldwide.
        """,
        metadata={"source": "langchain_overview.txt"}
    ),
    Document(
        page_content="""
        Groq provides ultra-fast AI inference chips called LPUs (Language Processing Units).
        LPUs achieve speeds exceeding 500 tokens per second for Llama 3 models.
        Groq was founded by Jonathan Ross, who previously co-founded the Google TPU project.
        Cats spend about 70 percent of their lives sleeping.
        """,
        metadata={"source": "groq_overview.txt"}
    )
]

console.print(Panel.fit("[bold cyan]01: Contextual Compression in RAG[/bold cyan]", border_style="cyan"))

# 2. Setup Embeddings & Base Vector Store Retriever
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(raw_docs, embeddings)
base_retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# 3. Setup LLM & Compressor
llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0)
compressor = LLMChainExtractor.from_llm(llm)

# 4. Wrap base retriever with ContextualCompressionRetriever
compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=base_retriever
)

# 5. Query and compare raw vs compressed retrieval
query = "What is the inference speed and founder background of Groq?"
console.print(f"\n[bold yellow]🔍 Query:[/bold yellow] [white]{query}[/white]\n")

console.print("[bold red]--- Standard Base Retrieval (Uncompressed Chunks) ---[/bold red]")
raw_retrieved = base_retriever.invoke(query)
for i, doc in enumerate(raw_retrieved, 1):
    console.print(f"[bold]Doc {i} ({doc.metadata['source']}):[/bold]")
    console.print(f"[dim]{doc.page_content.strip()}[/dim]\n")

console.print("[bold green]--- Contextual Compression Retrieval (Extracted Relevant Context) ---[/bold green]")
compressed_docs = compression_retriever.invoke(query)
for i, doc in enumerate(compressed_docs, 1):
    console.print(f"[bold]Compressed Doc {i} ({doc.metadata['source']}):[/bold]")
    console.print(f"[green]{doc.page_content.strip()}[/green]\n")
