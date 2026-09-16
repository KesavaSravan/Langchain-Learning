from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
import os
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0.7)

# Simulate a conversation
messages = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content="My name is Alex."),
    AIMessage(content="Hello Alex! Nice to meet you. How can I help you today?"),
    HumanMessage(content="What's my name?")
]

response = llm.invoke(messages)
print(response.content)
# Output: "Your name is Alex!"