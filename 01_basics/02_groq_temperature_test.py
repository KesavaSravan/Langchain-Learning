from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv
import time

load_dotenv()

print("🔬 Testing Different Temperatures with Groq\n")

question = "Write a creative name for a coffee shop."

for temp in [0.0, 0.5, 1.0]:
    print(f"\n{'='*60}")
    print(f"🌡️  Temperature: {temp}")
    print('='*60)
    
    llm = ChatGroq(
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        temperature=temp
    )
    
    start = time.time()
    response = llm.invoke(question)
    elapsed = time.time() - start
    
    print(f"Response: {response.content}")
    print(f"⚡ Speed: {elapsed:.2f} seconds")