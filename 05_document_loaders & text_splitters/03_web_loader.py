from langchain_community.document_loaders import WebBaseLoader

# Load from URL
loader = WebBaseLoader("https://python.langchain.com/docs/get_started/introduction")
documents = loader.load()

print(f"=== Loaded {len(documents)} documents ===\n")
print(f"Content length: {len(documents[0].page_content)} characters")
print(f"\nFirst 500 characters:")
print(documents[0].page_content[:500])
print(f"\nMetadata: {documents[0].metadata}")