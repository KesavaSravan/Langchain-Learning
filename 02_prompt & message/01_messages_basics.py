from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.7
)

# Method 1: Using message objects
messages = [
    SystemMessage(content="You are a helpful Python programming tutor. Keep answers concise and include examples."),
    HumanMessage(content="What is a list in Python?")
]

response = llm.invoke(messages)
print("=== Response ===")
print(response.content)
print("\n=== Type of response ===")
print(type(response))