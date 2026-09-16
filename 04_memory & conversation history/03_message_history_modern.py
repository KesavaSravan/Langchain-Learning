from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0.7)

# Create prompt with message history placeholder
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful AI assistant. Remember the conversation context."),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}")
])

# Create chain
chain = prompt | llm | StrOutputParser()

# Store conversation history
chat_history = []

def chat(user_input):
    """Chat with memory"""
    
    # Invoke chain with history
    response = chain.invoke({
        "chat_history": chat_history,
        "input": user_input
    })
    
    # Update history
    chat_history.append(HumanMessage(content=user_input))
    chat_history.append(AIMessage(content=response))
    
    return response

# Test it
print("User: Hi, I'm Alex and I love Python")
print(f"AI: {chat('Hi, I am Alex and I love Python')}\n")

print("User: What's my name?")
print(f"AI: {chat('What is my name?')}\n")

print("User: What programming language do I like?")
print(f"AI: {chat('What programming language do I like?')}\n")

# See history
print("\n=== Chat History ===")
for msg in chat_history:
    print(f"{msg.type}: {msg.content}")