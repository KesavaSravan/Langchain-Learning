from langchain_text_splitters import TokenTextSplitter

text = """
LangChain is a framework for developing applications powered by language models.
It enables applications that are context-aware and can reason.
The main value props of LangChain are components and off-the-shelf chains.
"""

# Split by tokens (actual LLM tokens)
splitter = TokenTextSplitter(
    chunk_size=50,       # 50 tokens per chunk
    chunk_overlap=10
)

chunks = splitter.split_text(text)

print(f"=== Created {len(chunks)} chunks ===\n")

for i, chunk in enumerate(chunks, 1):
    print(f"--- Chunk {i} ---")
    print(chunk)
    print()