from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0.7)

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}")
])

chain = prompt | llm | StrOutputParser()

# Full history
full_history = []

# Window size (keep last N messages)
WINDOW_SIZE = 4  # Keep last 2 exchanges (4 messages)

def get_windowed_history():
    """Return only last N messages"""
    return full_history[-WINDOW_SIZE:] if len(full_history) > WINDOW_SIZE else full_history

def chat(user_input):
    """Chat with windowed history"""
    
    # Use only recent history
    response = chain.invoke({
        "chat_history": get_windowed_history(),
        "input": user_input
    })
    
    # Store in full history
    full_history.append(HumanMessage(content=user_input))
    full_history.append(AIMessage(content=response))
    
    return response

# Test with many messages
print("=== Turn 1 ===")
print(f"AI: {chat('My name is Alex')}\n")

print("=== Turn 2 ===")
print(f"AI: {chat('I live in New York')}\n")

print("=== Turn 3 ===")
print(f"AI: {chat('I love Python programming')}\n")

print("=== Turn 4 ===")
print(f"AI: {chat('I work at TechCorp')}\n")

print("=== Turn 5 - Testing Memory ===")
print(f"AI: {chat('What is my name?')}\n")
# Should remember (within window)

print("=== Turn 6 - Testing Old Memory ===")
print(f"AI: {chat('Where do I live?')}\n")
# Might not remember (outside window)

print(f"\n=== Full History Length: {len(full_history)} ===")
print(f"=== Window History Length: {len(get_windowed_history())} ===")