from langchain_text_splitters import CharacterTextSplitter

# Sample text
text = """
LangChain is a framework for developing applications powered by language models.
It enables applications that are context-aware and reason.

The main value props of LangChain are:
1. Components: abstractions for working with language models
2. Off-the-shelf chains: assembly of components for higher-level tasks

LangChain provides many modules that can be used to build language model applications.
Modules can be used standalone or combined for complex use cases.
"""

# Create splitter
splitter = CharacterTextSplitter(
    separator="\n\n",      # Split on double newline
    chunk_size=100,        # Max characters per chunk
    chunk_overlap=20,      # Overlap between chunks
    length_function=len    # How to measure length
)

# Split text
chunks = splitter.split_text(text)

print(f"=== Created {len(chunks)} chunks ===\n")

for i, chunk in enumerate(chunks, 1):
    print(f"--- Chunk {i} ({len(chunk)} chars) ---")
    print(chunk)
    print()