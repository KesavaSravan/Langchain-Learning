from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0.7)

prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a personal assistant that remembers user details.
    
Track and remember:
- Name
- Profession
- Interests
- Location
- Any other personal details

When asked what you know, provide a organized summary."""),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}")
])

chain = prompt | llm | StrOutputParser()
chat_history = []

def chat(user_input):
    response = chain.invoke({
        "chat_history": chat_history,
        "input": user_input
    })
    
    chat_history.append(HumanMessage(content=user_input))
    chat_history.append(AIMessage(content=response))
    
    return response

# Test
print(chat("Hi, I'm Alex"))
print("\n" + chat("I'm a software engineer from Seattle"))
print("\n" + chat("I love hiking and photography"))
print("\n" + chat("What do you know about me?"))