from langchain_text_splitters import RecursiveCharacterTextSplitter

# Sample text
text = """
# LangChain Tutorial

## Introduction
LangChain is a framework for developing applications powered by language models.

## Key Features
- Document Loaders: Load data from various sources
- Text Splitters: Break documents into chunks
- Vector Stores: Store and retrieve embeddings
- Chains: Combine multiple components

## Getting Started
First, install LangChain:
pip install langchain

Then, import the necessary modules:
from langchain import LLMChain
"""

# Create recursive splitter (RECOMMENDED)
splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,        # Target chunk size
    chunk_overlap=50,      # Overlap between chunks
    length_function=len,
    separators=["\n\n", "\n", " ", ""]  # Try these in order
)

# Split text
chunks = splitter.split_text(text)

print(f"=== Created {len(chunks)} chunks ===\n")

for i, chunk in enumerate(chunks, 1):
    print(f"--- Chunk {i} ({len(chunk)} chars) ---")
    print(chunk)
    print("\n" + "="*60 + "\n")