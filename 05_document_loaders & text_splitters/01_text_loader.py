from langchain_community.document_loaders import TextLoader
from dotenv import load_dotenv

load_dotenv()

# Load text file
loader = TextLoader("sample.txt")
documents = loader.load()

print("=== Loaded Documents ===")
print(f"Number of documents: {len(documents)}")
print(f"\nType: {type(documents[0])}")
print(f"\n=== Content ===")
print(documents[0].page_content)
print(f"\n=== Metadata ===")
print(documents[0].metadata)