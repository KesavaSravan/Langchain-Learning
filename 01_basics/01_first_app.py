# groq_first.py
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

# Verify API key is loaded
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env file!")

print("🚀 Testing Groq with Llama 3.3 70B...\n")

# Initialize Groq LLM
llm = ChatGroq(
    model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),  # The exact model you mentioned!
    temperature=0.7,
    # Groq is SO fast, you'll be amazed!
)

# Test it
response = llm.invoke("Explain what LangChain is in one sentence.")

print("Response:", response.content)
print("\n✅ Groq is working!")