from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.documents import Document
import os
from dotenv import load_dotenv

load_dotenv()

print("🚀 Building Basic RAG System...\n")

# Step 1: Create knowledge base
print("📚 Step 1: Creating knowledge base...")

documents = [
    Document(
        page_content="LangChain is a framework for developing applications powered by language models. It provides tools for document loading, text splitting, embeddings, vector stores, and chains.",
        metadata={"source": "langchain_intro"}
    ),
    Document(
        page_content="RAG stands for Retrieval-Augmented Generation. It combines document retrieval with LLM generation to answer questions based on specific documents rather than just the model's training data.",
        metadata={"source": "rag_definition"}
    ),
    Document(
        page_content="Vector databases store embeddings and enable semantic search. Popular options include Chroma, FAISS, Pinecone, and Weaviate. They allow finding similar documents quickly.",
        metadata={"source": "vector_db_info"}
    ),
    Document(
        page_content="Embeddings are numerical representations of text that capture semantic meaning. Similar texts have similar embeddings, enabling semantic search beyond keyword matching.",
        metadata={"source": "embeddings_info"}
    ),
    Document(
        page_content="The best practices for RAG include: choosing appropriate chunk sizes, using quality embeddings, retrieving the right number of documents, and crafting good prompts.",
        metadata={"source": "rag_best_practices"}
    ),
]

# Step 2: Create embeddings
print("🧠 Step 2: Creating embeddings...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Step 3: Create vector store
print("💾 Step 3: Creating vector store...")
vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embeddings
)

# Step 4: Create retriever
print("🔍 Step 4: Setting up retriever...")
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 2}  # Retrieve top 2 documents
)

# Step 5: Create LLM
print("🤖 Step 5: Initializing LLM...")
llm = ChatGroq(
    model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
    temperature=0.3
)

# Step 6: Create RAG prompt
prompt = ChatPromptTemplate.from_template("""
You are a helpful assistant answering questions based on the provided context.

Context:
{context}

Question: {question}

Instructions:
- Answer based ONLY on the context provided
- If the context doesn't contain the answer, say "I don't have enough information to answer that."
- Be specific and cite relevant parts of the context
- Keep your answer concise and clear

Answer:
""")

# Step 7: Format documents function
def format_docs(docs):
    """Combine retrieved documents into a single string"""
    return "\n\n".join([
        f"Source: {doc.metadata['source']}\n{doc.page_content}"
        for doc in docs
    ])

# Step 8: Create RAG chain
print("⛓️  Step 6: Building RAG chain...")

rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)

print("✅ RAG System Ready!\n")
print("="*60)

# Test the system
test_questions = [
    "What is RAG?",
    "What are embeddings?",
    "What is LangChain used for?",
    "How many planets are in the solar system?"  # Not in our docs!
]

for question in test_questions:
    print(f"\n❓ Question: {question}")
    answer = rag_chain.invoke(question)
    print(f"💬 Answer: {answer}")
    print("-"*60)