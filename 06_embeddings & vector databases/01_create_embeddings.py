from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

load_dotenv()

# Initialize embedding model (FREE, runs locally!)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Create embeddings for text
text = "I love programming in Python"
vector = embeddings.embed_query(text)

print("=== Text ===")
print(text)
print(f"\n=== Embedding ===")
print(f"Type: {type(vector)}")
print(f"Dimensions: {len(vector)}")
print(f"First 10 values: {vector[:10]}")
print(f"Last 10 values: {vector[-10:]}")