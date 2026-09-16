from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
import os
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0.7)

# Start with system message
conversation_history = [
    SystemMessage(content="You are a helpful assistant. Be friendly and remember context.")
]

def chat(user_message):
    """Send message and update history"""
    
    # Add user message to history
    conversation_history.append(HumanMessage(content=user_message))
    
    # Get AI response
    response = llm.invoke(conversation_history)
    
    # Add AI response to history
    conversation_history.append(response)
    
    return response.content

# Test conversation
print("User: Hi, my name is Alex")
print(f"AI: {chat('Hi, my name is Alex')}\n")

print("User: What's my name?")
print(f"AI: {chat('What is my name?')}\n")

print("User: What did we talk about?")
print(f"AI: {chat('What did we talk about?')}\n")

# See the full history
print("\n=== Full Conversation History ===")
for msg in conversation_history:
    print(f"{msg.type}: {msg.content}")