from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

documents = [
    Document(page_content="LangChain is a framework for LLM applications"),
    Document(page_content="Python is a versatile programming language"),
    Document(page_content="LangChain helps build AI applications"),
    Document(page_content="Dogs are loyal pets"),
    Document(page_content="LangChain provides tools for document processing"),
]

vectorstore = Chroma.from_documents(documents, embeddings)

# Search with scores
query = "What is LangChain?"
results = vectorstore.similarity_search_with_score(query, k=5)

print(f"🔍 Query: '{query}'\n")
print("=== Results with Similarity Scores ===\n")

for doc, score in results:
    print(f"Score: {score:.4f}")
    print(f"Content: {doc.page_content}\n")