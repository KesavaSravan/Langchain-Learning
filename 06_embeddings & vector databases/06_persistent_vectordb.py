from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Create documents
documents = [
    Document(page_content="LangChain simplifies LLM application development"),
    Document(page_content="Vector databases enable semantic search"),
    Document(page_content="Embeddings capture text meaning as numbers"),
]

# Create and persist database
print("💾 Creating persistent vector database...")

vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    persist_directory="./chroma_db"  # Save to disk!
)

print("✅ Database saved to ./chroma_db\n")

# Test search
results = vectorstore.similarity_search("What are embeddings?", k=2)
print("🔍 Search results:")
for doc in results:
    print(f"  - {doc.page_content}")

print("\n" + "="*60)
print("\n📂 Loading from disk...")

# Load existing database
vectorstore_loaded = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

print("✅ Database loaded!\n")

# Search again
results = vectorstore_loaded.similarity_search("semantic search", k=2)
print("🔍 Search results from loaded DB:")
for doc in results:
    print(f"  - {doc.page_content}")