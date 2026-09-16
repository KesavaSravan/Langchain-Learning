"""
Module 09: Advanced RAG - Script 02: Document Reranking
Demonstrates two-stage retrieval:
1. Fast first-stage vector retrieval retrieving top-K candidate documents.
2. High-precision LLM reranker that scores and sorts candidate documents by relevance.
"""

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field
from typing import List
import os
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

load_dotenv()
console = Console()

# Sample documents for an AI engineering knowledge base
documents = [
    Document(page_content="Fine-tuning adjusts model weights on a task-specific dataset.", metadata={"id": 1, "topic": "Fine-Tuning"}),
    Document(page_content="Retrieval-Augmented Generation (RAG) fetches documents dynamically at inference time without retraining.", metadata={"id": 2, "topic": "RAG"}),
    Document(page_content="Quantization reduces model precision from 16-bit to 4-bit or 8-bit to decrease memory usage.", metadata={"id": 3, "topic": "Quantization"}),
    Document(page_content="Hybrid search combines sparse keyword matching like BM25 with dense embedding similarity.", metadata={"id": 4, "topic": "Search"}),
    Document(page_content="Prompt caching stores KV cache prefixes across API calls to slash latency and costs.", metadata={"id": 5, "topic": "Performance"}),
    Document(page_content="Vector databases store high-dimensional embeddings for nearest neighbor search.", metadata={"id": 6, "topic": "Vector DB"})
]

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(documents, embeddings)
base_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

query = "How can I make an LLM use custom company data without updating its weights?"

# Stage 1: Vector retrieval
candidates = base_retriever.invoke(query)

console.print(f"[bold yellow]🔍 Query:[/bold yellow] [white]{query}[/white]\n")
console.print("[bold cyan]Stage 1 Candidates (Dense Vector Search Top 5):[/bold cyan]")
for doc in candidates:
    console.print(f" - [ID {doc.metadata['id']}] [{doc.metadata['topic']}] {doc.page_content}")

# Stage 2: Reranking with LLM
class RerankedItem(BaseModel):
    id: int = Field(description="The document id")
    score: int = Field(description="Relevance score from 0 to 100")
    reasoning: str = Field(description="Brief reason for score")

class RerankResult(BaseModel):
    ranking: List[RerankedItem] = Field(description="Ranked list of documents")

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0)
parser = JsonOutputParser(pydantic_object=RerankResult)

rerank_prompt = PromptTemplate(
    template="""
    You are an expert search reranker. Score each document from 0 to 100 based on how directly it answers the user query.
    
    Query: {query}
    
    Documents to score:
    {docs}
    
    {format_instructions}
    """,
    input_variables=["query", "docs"],
    partial_variables={"format_instructions": parser.get_format_instructions()}
)

formatted_docs = "\n".join([f"ID: {d.metadata['id']} | Content: {d.page_content}" for d in candidates])
rerank_chain = rerank_prompt | llm | parser

rerank_output = rerank_chain.invoke({"query": query, "docs": formatted_docs})

table = Table(title="\nStage 2: Reranked Document Results", show_lines=True)
table.add_column("Rank", justify="center", style="cyan")
table.add_column("Doc ID", justify="center", style="magenta")
table.add_column("Score", justify="center", style="green")
table.add_column("Reasoning", style="white")

sorted_ranking = sorted(rerank_output["ranking"], key=lambda x: x["score"], reverse=True)
for rank, item in enumerate(sorted_ranking, 1):
    table.add_row(str(rank), str(item["id"]), f"{item['score']}/100", item["reasoning"])

console.print(table)
