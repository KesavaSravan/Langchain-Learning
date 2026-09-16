from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
import os
from dotenv import load_dotenv

load_dotenv()

# Documents with rich metadata
documents = [
    Document(
        page_content="Q3 2024 revenue increased by 25% year-over-year.",
        metadata={"type": "financial", "year": 2024, "quarter": "Q3"}
    ),
    Document(
        page_content="Q2 2024 showed steady growth with 15% increase.",
        metadata={"type": "financial", "year": 2024, "quarter": "Q2"}
    ),
    Document(
        page_content="New product launch scheduled for Q4 2024.",
        metadata={"type": "product", "year": 2024, "quarter": "Q4"}
    ),
    Document(
        page_content="Customer satisfaction scores reached 92% in Q3 2024.",
        metadata={"type": "customer", "year": 2024, "quarter": "Q3"}
    ),
]

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma.from_documents(documents, embeddings)

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0.3)

def filtered_rag(question, filter_dict=None):
    """RAG with metadata filtering"""
    
    # Create retriever with filter
    if filter_dict:
        retriever = vectorstore.as_retriever(
            search_kwargs={
                "k": 3,
                "filter": filter_dict  # Filter by metadata!
            }
        )
    else:
        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    # Retrieve
    docs = retriever.invoke(question)
    
    print(f"🔍 Filter: {filter_dict}")
    print(f"📄 Retrieved {len(docs)} documents\n")
    
    for doc in docs:
        print(f"  - {doc.page_content}")
        print(f"    Metadata: {doc.metadata}\n")
    
    # Generate answer
    context = "\n\n".join([doc.page_content for doc in docs])
    
    prompt = ChatPromptTemplate.from_template("""
Context:
{context}

Question: {question}

Answer:
""")
    
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})
    
    return answer

# Test with different filters
print("="*60)
print("\n❓ Question: What's the latest financial performance?")
print("\n--- Without Filter ---")
answer1 = filtered_rag("What's the latest financial performance?")
print(f"💬 {answer1}\n")

print("="*60)
print("\n--- With Q3 Filter ---")
answer2 = filtered_rag(
    "What's the latest performance?",
    filter_dict={"quarter": "Q3"}
)
print(f"💬 {answer2}\n")

print("="*60)
print("\n--- With Type Filter ---")
answer3 = filtered_rag(
    "Tell me about our finances",
    filter_dict={"type": "financial"}
)
print(f"💬 {answer3}")