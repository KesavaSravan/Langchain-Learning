from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

# Initialize embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Create sample documents
documents = [
    Document(page_content="Python is a programming language", metadata={"source": "doc1"}),
    Document(page_content="Java is used for enterprise applications", metadata={"source": "doc2"}),
    Document(page_content="Machine learning uses Python", metadata={"source": "doc3"}),
    Document(page_content="Cooking pasta takes 10 minutes", metadata={"source": "doc4"}),
    Document(page_content="Python is great for data science", metadata={"source": "doc5"}),
]

print("📚 Creating vector database...")

# Create vector database
vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    collection_name="my_collection"
)

print("✅ Vector database created!\n")

# Search for similar documents
query = "Tell me about Python"
print(f"🔍 Query: '{query}'")
print("\n=== Top 3 Results ===\n")

results = vectorstore.similarity_search(query, k=3)

for i, doc in enumerate(results, 1):
    print(f"{i}. {doc.page_content}")
    print(f"   Source: {doc.metadata['source']}\n")