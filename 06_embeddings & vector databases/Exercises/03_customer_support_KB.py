from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
import os
from dotenv import load_dotenv

load_dotenv()

# Company knowledge base documents
kb_documents = [
    Document(
        page_content="Our return policy: 30-day money-back guarantee on all products.",
        metadata={"category": "returns", "department": "customer_service"}
    ),
    Document(
        page_content="Shipping: Free shipping on orders over $50. Standard delivery 3-5 business days.",
        metadata={"category": "shipping", "department": "logistics"}
    ),
    Document(
        page_content="Technical support: Available 24/7 via chat, email, or phone at 1-800-SUPPORT.",
        metadata={"category": "support", "department": "tech_support"}
    ),
    Document(
        page_content="Product warranty: All electronics come with 1-year manufacturer warranty.",
        metadata={"category": "warranty", "department": "customer_service"}
    ),
]

# Create vector store
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma.from_documents(
    documents=kb_documents,
    embedding=embeddings,
    persist_directory="./support_kb"
)

# Setup support bot
llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0.7)

prompt = ChatPromptTemplate.from_template("""
You are a helpful customer support agent.

Use this company information to answer the question:
{context}

Question: {question}

Provide a helpful, friendly response. If you need to transfer to a specific department, mention it.

Answer:
""")

def get_support_answer(question):
    """Get answer from support KB"""
    # Retrieve relevant info
    results = vectorstore.similarity_search(question, k=2)
    context = "\n\n".join([doc.page_content for doc in results])
    
    # Generate answer
    from langchain_core.output_parsers import StrOutputParser
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"context": context, "question": question})

# Test
print("Customer: How do I return a product?")
print(f"Bot: {get_support_answer('How do I return a product?')}\n")

print("Customer: Do you offer free shipping?")
print(f"Bot: {get_support_answer('Do you offer free shipping?')}")