from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
import os
from dotenv import load_dotenv

load_dotenv()

# Setup (same as before)
documents = [
    Document(
        page_content="Our company offers a 30-day money-back guarantee on all products. Returns are free and easy.",
        metadata={"source": "return_policy.pdf", "page": 1}
    ),
    Document(
        page_content="Free shipping on orders over $50. Standard delivery takes 3-5 business days.",
        metadata={"source": "shipping_info.pdf", "page": 1}
    ),
    Document(
        page_content="24/7 customer support available via chat, email, or phone. Average response time: 2 hours.",
        metadata={"source": "support_info.pdf", "page": 1}
    ),
]

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma.from_documents(documents, embeddings)

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0.3)

# RAG with sources
prompt = ChatPromptTemplate.from_template("""
Answer the question based on the context. 

At the end of your answer, list the sources used in this format:
Sources: [source1, source2]

Context:
{context}

Question: {question}

Answer:
""")

def format_docs_with_sources(docs):
    """Format docs with source info"""
    formatted = []
    for doc in docs:
        source = doc.metadata.get('source', 'unknown')
        page = doc.metadata.get('page', 'N/A')
        formatted.append(f"[{source}, Page {page}]\n{doc.page_content}")
    return "\n\n".join(formatted)

# Create RAG chain
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

rag_chain = (
    {
        "context": retriever | format_docs_with_sources,
        "question": lambda x: x
    }
    | prompt
    | llm
    | StrOutputParser()
)

# Test
questions = [
    "What's the return policy?",
    "How can I contact support?",
    "Do you offer free shipping?"
]

for question in questions:
    print(f"\n❓ {question}")
    answer = rag_chain.invoke(question)
    print(f"💬 {answer}\n")
    print("-"*60)