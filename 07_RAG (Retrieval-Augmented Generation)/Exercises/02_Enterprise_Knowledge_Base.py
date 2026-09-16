from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
import os
from dotenv import load_dotenv
from datetime import datetime

load_dotenv()

# Enterprise documents with metadata
documents = [
    Document(
        page_content="Employee onboarding process: Complete HR forms, IT setup, manager meeting within first week.",
        metadata={"department": "HR", "category": "onboarding", "last_updated": "2024-01-15"}
    ),
    Document(
        page_content="PTO policy: 15 days vacation, 10 sick days, 10 holidays. Must request 2 weeks in advance.",
        metadata={"department": "HR", "category": "benefits", "last_updated": "2024-02-01"}
    ),
    Document(
        page_content="VPN setup: Download Cisco AnyConnect, use corporate credentials, enable 2FA.",
        metadata={"department": "IT", "category": "access", "last_updated": "2024-03-10"}
    ),
    Document(
        page_content="Expense reporting: Submit via Concur within 30 days, manager approval required.",
        metadata={"department": "Finance", "category": "expenses", "last_updated": "2024-01-20"}
    ),
]

# Setup
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma.from_documents(documents, embeddings)
llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0.3)

# Enterprise RAG prompt
prompt = ChatPromptTemplate.from_template("""
You are an enterprise knowledge assistant.

Context:
{context}

Question: {question}

Provide a clear answer and mention:
- Which department owns this information
- When it was last updated
- If the employee should contact someone for more details

Answer:
""")

def enterprise_rag(question, department_filter=None):
    """Enterprise RAG with optional department filter"""
    
    # Filter by department if specified
    if department_filter:
        retriever = vectorstore.as_retriever(
            search_kwargs={
                "k": 2,
                "filter": {"department": department_filter}
            }
        )
    else:
        retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
    
    # Format with metadata
    def format_docs(docs):
        formatted = []
        for doc in docs:
            dept = doc.metadata.get('department', 'Unknown')
            updated = doc.metadata.get('last_updated', 'Unknown')
            formatted.append(
                f"[Department: {dept}, Updated: {updated}]\n{doc.page_content}"
            )
        return "\n\n".join(formatted)
    
    chain = (
        {
            "context": retriever | format_docs,
            "question": lambda x: x
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return chain.invoke(question)

# Test
print("🏢 Enterprise Knowledge Base\n")
print("="*60)

questions = [
    "How do I request time off?",
    "How do I set up VPN?",
    "What's the onboarding process?"
]

for q in questions:
    print(f"\n❓ {q}")
    answer = enterprise_rag(q)
    print(f"💬 {answer}\n")
    print("-"*60)