from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0.7)

# Create prompt with history placeholder
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Remember the conversation context."),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}")
])

# Create chain
chain = prompt | llm | StrOutputParser()

# This is our "memory" - just a list!
chat_history = []

def chat(user_input):
    """Chat function with memory"""
    
    # Get response with history
    response = chain.invoke({
        "chat_history": chat_history,
        "input": user_input
    })
    
    # Update history (this is our "memory")
    chat_history.append(HumanMessage(content=user_input))
    chat_history.append(AIMessage(content=response))
    
    return response

# Test conversation
print("=== Turn 1 ===")
print(f"User: Hi, I'm learning LangChain")
print(f"AI: {chat('Hi, I am learning LangChain')}\n")

print("=== Turn 2 ===")
print(f"User: What am I learning?")
print(f"AI: {chat('What am I learning?')}\n")

print("=== Turn 3 ===")
print(f"User: Tell me what we've discussed")
print(f"AI: {chat('Tell me what we have discussed')}\n")

# View memory contents
print("=== Memory Contents ===")
print(f"Total messages: {len(chat_history)}")
for i, msg in enumerate(chat_history, 1):
    print(f"{i}. {msg.type}: {msg.content[:50]}...")