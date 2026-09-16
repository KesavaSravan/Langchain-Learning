"""
Module 09: Advanced RAG - Script 04: Parent Document Retriever
Demonstrates decoupling the retrieval chunk size from the synthesis context size.
Embeds small, precise child chunks for high-quality semantic search,
but fetches the full parent document to provide rich, coherent context to the LLM.
"""

try:
    from langchain_classic.retrievers import ParentDocumentRetriever
except ImportError:
    from langchain.retrievers import ParentDocumentRetriever
from langchain.storage import InMemoryStore
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv
from rich.console import Console

load_dotenv()
console = Console()

# Sample long document
long_doc_content = """
Chapter 1: The Foundations of Transformer Architecture
Transformers rely on self-attention mechanisms to weigh the significance of different tokens in a sequence.
Introduced in 'Attention Is All You Need' by Vaswani et al. (2017), transformers replaced recurrent neural networks.
The key innovation is multi-head self-attention, enabling parallel computation across GPUs.

Chapter 2: Scaling Laws and Large Language Models
As models scaled from GPT-2 (1.5B parameters) to GPT-3 (175B) and LLaMA-3 (70B), emergent capabilities appeared.
Empirical scaling laws show power-law relationships between model performance, dataset size, and compute budget.
Chinchilla scaling laws further established the optimal balance between token count and parameter count during pretraining.

Chapter 3: Alignment and Reinforcement Learning
Pretrained base models generate probable text completions but can hallucinate or output unsafe content.
Reinforcement Learning from Human Feedback (RLHF) and Direct Preference Optimization (DPO) align models with human intent.
Alignment ensures models are helpful, honest, and harmless (the 3 H's of AI safety).
"""

full_doc = Document(
    page_content=long_doc_content,
    metadata={"source": "llm_architecture_guide.txt", "author": "AI Research Team"}
)

# 1. Setup Parent & Child Splitters
# Parent splitter (larger chunks or full docs)
parent_splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
# Child splitter (small, fine-grained chunks for high-precision vector search)
child_splitter = RecursiveCharacterTextSplitter(chunk_size=120, chunk_overlap=20)

# 2. Setup Vectorstore & Document Docstore
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents([Document(page_content="init")], embeddings)
docstore = InMemoryStore()

# 3. Initialize Parent Document Retriever
retriever = ParentDocumentRetriever(
    vectorstore=vectorstore,
    docstore=docstore,
    child_splitter=child_splitter,
    parent_splitter=parent_splitter
)

# Add parent documents to the retriever
retriever.add_documents([full_doc])

# 4. Perform Retrieval
query = "What are Chinchilla scaling laws and why do they matter?"
console.print(f"[bold yellow]🔍 Query:[/bold yellow] [white]{query}[/white]\n")

retrieved_parents = retriever.invoke(query)

console.print(f"[bold green]Retrieved {len(retrieved_parents)} Parent Document(s):[/bold green]")
for i, p_doc in enumerate(retrieved_parents, 1):
    console.print(f"\n[bold cyan]--- Parent Document {i} ---[/bold cyan]")
    console.print(f"[white]{p_doc.page_content.strip()}[/white]")

# 5. Answer with LLM using Parent Context
llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0)
prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer the user question strictly using the provided context.\n\nContext:\n{context}"),
    ("human", "{question}")
])

rag_chain = prompt | llm | StrOutputParser()
answer = rag_chain.invoke({"context": retrieved_parents[0].page_content, "question": query})

console.print("\n[bold green]💬 Answer from Parent Context:[/bold green]")
console.print(f"[white]{answer}[/white]")
