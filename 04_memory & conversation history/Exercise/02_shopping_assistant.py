from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0.7)

prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful shopping assistant.

Remember:
- Items the user wants to buy
- Their budget
- Their preferences

Help them make good purchasing decisions.
When asked for summary, list all items and total estimated cost."""),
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
print(chat("I want to buy a laptop, budget is $1000"))
print("\n" + chat("I also need a monitor"))
print("\n" + chat("What's my shopping list so far?"))