from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0.7)

prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a customer support agent for TechStore.

Company Policies:
- 30-day return policy
- Free shipping over $50
- 24/7 support available
- Price match guarantee

Guidelines:
- Be empathetic and professional
- Track customer issues throughout conversation
- Offer solutions proactively
- Escalate to human if needed

Remember customer details and their issues."""),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}")
])

chain = prompt | llm | StrOutputParser()
chat_history = []

def support_chat(user_input):
    response = chain.invoke({
        "chat_history": chat_history,
        "input": user_input
    })
    
    chat_history.append(HumanMessage(content=user_input))
    chat_history.append(AIMessage(content=response))
    
    return response

# Simulate support conversation
print("Customer: I received a damaged laptop")
print(f"Agent: {support_chat('I received a damaged laptop')}\n")

print("Customer: I bought it 2 weeks ago")
print(f"Agent: {support_chat('I bought it 2 weeks ago')}\n")

print("Customer: What are my options?")
print(f"Agent: {support_chat('What are my options?')}\n")