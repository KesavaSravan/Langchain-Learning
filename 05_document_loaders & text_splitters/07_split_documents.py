from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load document
loader = TextLoader("sample.txt")
documents = loader.load()

print(f"=== Original Document ===")
print(f"Length: {len(documents[0].page_content)} chars")
print(f"Metadata: {documents[0].metadata}\n")

# Create splitter
splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20
)

# Split documents (preserves metadata!)
split_docs = splitter.split_documents(documents)

print(f"=== Split into {len(split_docs)} chunks ===\n")

for i, doc in enumerate(split_docs, 1):
    print(f"--- Chunk {i} ---")
    print(f"Content: {doc.page_content}")
    print(f"Metadata: {doc.metadata}")
    print()