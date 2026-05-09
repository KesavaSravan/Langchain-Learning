from langchain_community.document_loaders import DirectoryLoader, TextLoader

# Load all .txt files from directory
loader = DirectoryLoader(
    "data/",
    glob="**/*.txt",
    loader_cls=TextLoader
)

documents = loader.load()

print(f"=== Loaded {len(documents)} documents ===\n")

for i, doc in enumerate(documents, 1):
    print(f"--- Document {i} ---")
    print(f"Source: {doc.metadata['source']}")
    print(f"Content: {doc.page_content}\n")