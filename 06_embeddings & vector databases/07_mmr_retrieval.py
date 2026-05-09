from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

documents = [
    Document(page_content="Python is great for web development with Django"),
    Document(page_content="Python is excellent for web development with Flask"),
    Document(page_content="Python is good for web development with FastAPI"),
    Document(page_content="Python is powerful for data science with pandas"),
    Document(page_content="Python is used in machine learning with scikit-learn"),
]

vectorstore = Chroma.from_documents(documents, embeddings)

query = "Python web development"

print("🔍 Regular Similarity Search (might return duplicates):\n")
results = vectorstore.similarity_search(query, k=3)
for i, doc in enumerate(results, 1):
    print(f"{i}. {doc.page_content}")

print("\n" + "="*60)
print("\n🎯 MMR Search (returns diverse results):\n")

results_mmr = vectorstore.max_marginal_relevance_search(query, k=3)
for i, doc in enumerate(results_mmr, 1):
    print(f"{i}. {doc.page_content}")