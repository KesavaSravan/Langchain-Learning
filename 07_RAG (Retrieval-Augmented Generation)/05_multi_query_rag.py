from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
import os
from dotenv import load_dotenv

load_dotenv()

# Setup
documents = [
    Document(page_content="Machine learning is a subset of AI that enables systems to learn from data."),
    Document(page_content="Deep learning uses neural networks with multiple layers to process complex patterns."),
    Document(page_content="Supervised learning trains models using labeled data with known outcomes."),
    Document(page_content="Unsupervised learning finds patterns in unlabeled data without predefined categories."),
]

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma.from_documents(documents, embeddings)

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0.7)

# Multi-query generator
multi_query_prompt = ChatPromptTemplate.from_template("""
Generate 3 different versions of the question to retrieve relevant documents.

Original question: {question}

Return only the 3 questions, one per line, without numbering.

Questions:
""")

query_generator = multi_query_prompt | llm | StrOutputParser()

def multi_query_rag(question):
    """RAG with multiple query variations"""
    
    print(f"Original: {question}\n")
    
    # Generate multiple queries
    queries = query_generator.invoke({"question": question})
    query_list = [q.strip() for q in queries.split('\n') if q.strip()]
    
    print("Generated queries:")
    for q in query_list:
        print(f"  - {q}")
    print()
    
    # Retrieve for each query
    all_docs = []
    for query in query_list:
        docs = vectorstore.similarity_search(query, k=1)
        all_docs.extend(docs)
    
    # Remove duplicates
    unique_docs = list({doc.page_content: doc for doc in all_docs}.values())
    
    print(f"Retrieved {len(unique_docs)} unique documents\n")
    
    # Generate answer
    context = "\n\n".join([doc.page_content for doc in unique_docs])
    
    rag_prompt = ChatPromptTemplate.from_template("""
Context:
{context}

Question: {question}

Answer:
""")
    
    chain = rag_prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})
    
    return answer

# Test
question = "How do computers learn?"
print(f"❓ Question: {question}")
print("="*60 + "\n")
answer = multi_query_rag(question)
print(f"\n💬 Answer: {answer}")