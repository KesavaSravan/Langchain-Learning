from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv
import time

load_dotenv()

def test_model(model_name):
    """Test a Groq model"""
    llm = ChatGroq(model=model_name, temperature=0.7)
    
    question = "What is the difference between a list and tuple in Python?"
    
    start = time.time()
    response = llm.invoke(question)
    elapsed = time.time() - start
    
    print(f"\n{'='*70}")
    print(f"Model: {model_name}")
    print(f"Speed: {elapsed:.2f} seconds")
    print(f"Response: {response.content[:200]}...")  # First 200 chars
    print('='*70)

print("🔬 Comparing Groq Models\n")

# Test different models
models = [
    os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
    "llama-3.1-8b-instant",
]

for model in models:
    try:
        test_model(model)
    except Exception as e:
        print(f"❌ Error with {model}: {e}")