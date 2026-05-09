from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os

# Load PDF
loader = PyPDFLoader("../sample.pdf")
documents = loader.load()

print(f"📄 Loaded {len(documents)} pages")

# Split into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = splitter.split_documents(documents)

print(f"✂️  Split into {len(chunks)} chunks")
print(f"📊 Average chunk size: {sum(len(c.page_content) for c in chunks) / len(chunks):.0f} chars")

# Save chunks
os.makedirs("chunks", exist_ok=True)

for i, chunk in enumerate(chunks, 1):
    with open(f"chunks/chunk_{i:03d}.txt", "w") as f:
        f.write(chunk.page_content)

print(f"💾 Saved {len(chunks)} chunks to chunks/ directory")