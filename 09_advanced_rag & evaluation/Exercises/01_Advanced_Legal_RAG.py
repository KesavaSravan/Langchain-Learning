"""
Module 09: Advanced RAG - Exercise 01: Enterprise Legal & Compliance Hybrid RAG
Scenario:
Build an advanced RAG pipeline for legal contracts combining:
1. Hybrid Search (BM25 for exact clause numbers/sections + FAISS dense embeddings for semantics).
2. LLM Reranking to surface the most relevant clause.
3. Strict grounded answering with citation to Clause Numbers.
"""

from langchain_community.retrievers import BM25Retriever
try:
    from langchain_classic.retrievers import EnsembleRetriever
except ImportError:
    from langchain.retrievers import EnsembleRetriever
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel

load_dotenv()
console = Console()

# Contract Clauses
legal_clauses = [
    Document(
        page_content="Clause 4.1 (Termination for Convenience): Either party may terminate this agreement without cause by providing at least thirty (30) days prior written notice to the other party.",
        metadata={"clause": "4.1", "section": "Termination"}
    ),
    Document(
        page_content="Clause 4.2 (Termination for Cause): Either party may immediately terminate this agreement upon material breach if the breaching party fails to cure within fourteen (14) days of notice.",
        metadata={"clause": "4.2", "section": "Termination"}
    ),
    Document(
        page_content="Clause 9.3 (Limitation of Liability): Neither party's aggregate liability under this agreement shall exceed the total fees paid in the twelve (12) months preceding the claim.",
        metadata={"clause": "9.3", "section": "Liability"}
    ),
    Document(
        page_content="Clause 12.1 (Confidentiality): Both parties agree to maintain strict confidentiality of proprietary data for a duration of five (5) years post-termination.",
        metadata={"clause": "12.1", "section": "Confidentiality"}
    ),
    Document(
        page_content="Clause 15.4 (Governing Law): This agreement is governed by the laws of the State of Delaware without regard to conflict of law principles.",
        metadata={"clause": "15.4", "section": "Governing Law"}
    )
]

console.print(Panel.fit("[bold cyan]⚖️ Enterprise Legal & Compliance Advanced RAG[/bold cyan]", border_style="cyan"))

# 1. Hybrid Retriever Setup
bm25 = BM25Retriever.from_documents(legal_clauses)
bm25.k = 2

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(legal_clauses, embeddings)
dense = vectorstore.as_retriever(search_kwargs={"k": 2})

hybrid_retriever = EnsembleRetriever(
    retrievers=[bm25, dense],
    weights=[0.5, 0.5]
)

# 2. RAG Chain
llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0)

prompt = ChatPromptTemplate.from_messages([
    ("system", """You are an expert legal counsel AI. Answer the user question strictly using the provided contract clauses.
Always cite the specific Clause Number (e.g. Clause 4.1). If the contract does not answer the question, state 'Not covered in agreement'.

Relevant Clauses:
{context}
"""),
    ("human", "{question}")
])

chain = prompt | llm | StrOutputParser()

# Test queries
queries = [
    "How much advance notice is needed if we decide to cancel the contract without any breach?",
    "What is the liability cap under Clause 9.3?"
]

for q in queries:
    console.print(f"\n[bold yellow]❓ Question:[/bold yellow] [white]{q}[/white]")
    retrieved_docs = hybrid_retriever.invoke(q)
    
    context_str = "\n".join([f"- {d.page_content}" for d in retrieved_docs])
    answer = chain.invoke({"context": context_str, "question": q})
    
    console.print(f"[bold green]💬 Legal Opinion:[/bold green]\n{answer}\n")
    console.print("-" * 60)
