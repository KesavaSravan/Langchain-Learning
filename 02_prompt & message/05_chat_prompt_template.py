from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
import os
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0.7)

# Create a chat template
template = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful {role}. Answer concisely."),
    ("human", "{question}")
])

# Use it
prompt = template.format_messages(
    role="Python tutor",
    question="What is a dictionary in Python?"
)

print("=== Formatted Messages ===")
for msg in prompt:
    print(f"{msg.type}: {msg.content}")

response = llm.invoke(prompt)
print("\n=== Response ===")
print(response.content)