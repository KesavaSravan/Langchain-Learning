from langchain_huggingface import HuggingFaceEmbeddings
import numpy as np

# Initialize embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Create embeddings for different texts
texts = [
    "I love Python programming",
    "I enjoy coding in Python",
    "The weather is nice today",
    "I like writing Python code"
]

vectors = [embeddings.embed_query(text) for text in texts]

# Calculate cosine similarity
def cosine_similarity(v1, v2):
    """Calculate similarity between two vectors (0-1, higher = more similar)"""
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

# Compare all pairs
print("=== Similarity Scores ===\n")
for i, text1 in enumerate(texts):
    for j, text2 in enumerate(texts):
        if i < j:  # Only compare each pair once
            similarity = cosine_similarity(vectors[i], vectors[j])
            print(f"'{text1}'")
            print(f"  vs")
            print(f"'{text2}'")
            print(f"  Similarity: {similarity:.4f}\n")