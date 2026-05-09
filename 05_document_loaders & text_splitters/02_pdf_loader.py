from langchain_community.document_loaders import PyPDFLoader

# Load PDF
loader = PyPDFLoader("sample.pdf")
documents = loader.load()

print(f"=== Loaded {len(documents)} pages ===\n")

for i, doc in enumerate(documents, 1):
    print(f"--- Page {i} ---")
    print(f"Content: {doc.page_content[:200]}...")
    print(f"Metadata: {doc.metadata}\n")