from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
import os
from dotenv import load_dotenv

load_dotenv()

# Setup documents
documents = [
    Document(page_content="LangChain provides document loaders for PDFs, text files, web pages, and databases."),
    Document(page_content="Text splitters in LangChain help chunk documents into manageable pieces for processing."),
    Document(page_content="Vector databases like Chroma and FAISS enable semantic search in LangChain applications."),
    Document(page_content="LangChain chains connect multiple components together for complex workflows."),
]

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma.from_documents(documents, embeddings)

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0.3)

# Query transformation prompt
query_transformer = ChatPromptTemplate.from_template("""
You are a query transformation expert. Transform the user's vague query into a clear, specific search query.

Original query: {query}

Return ONLY the transformed query, nothing else.

Transformed query:
""")

# Transform query
transform_chain = query_transformer | llm | StrOutputParser()

# RAG prompt
rag_prompt = ChatPromptTemplate.from_template("""
Context:
{context}

Question: {question}

Answer:
""")

def rag_with_transform(question):
    """RAG with query transformation"""
    
    # Step 1: Transform vague query
    print(f"Original: {question}")
    transformed = transform_chain.invoke({"query": question})
    print(f"Transformed: {transformed}\n")
    
    # Step 2: Retrieve with transformed query
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
    docs = retriever.invoke(transformed)
    context = "\n\n".join([doc.page_content for doc in docs])
    
    # Step 3: Generate answer
    chain = rag_prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})
    
    return answer

# Test with vague queries
vague_queries = [
    "langchain stuff",
    "splitting things",
    "search databases"
]

for query in vague_queries:
    print(f"❓ Question: {query}")
    answer = rag_with_transform(query)
    print(f"💬 Answer: {answer}\n")
    print("-"*60 + "\n")