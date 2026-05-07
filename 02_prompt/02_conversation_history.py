from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.7)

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