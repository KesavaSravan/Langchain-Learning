from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0.7)

# Summary prompt
summary_prompt = ChatPromptTemplate.from_template("""
Summarize this conversation in 2-3 sentences, preserving key facts:

{conversation}

Summary:
""")

summary_chain = summary_prompt | llm | StrOutputParser()

# Chat prompt
chat_prompt = ChatPromptTemplate.from_template("""
Previous conversation summary: {summary}

Current question: {input}

Response:
""")

chat_chain = chat_prompt | llm | StrOutputParser()

# Storage
conversation_text = ""
summary = "No previous conversation."

def chat(user_input):
    """Chat with summary memory"""
    global conversation_text, summary
    
    # Get response
    response = chat_chain.invoke({
        "summary": summary,
        "input": user_input
    })
    
    # Update conversation text
    conversation_text += f"\nUser: {user_input}\nAI: {response}"
    
    # Regenerate summary every 3 exchanges
    if conversation_text.count("User:") >= 3:
        summary = summary_chain.invoke({"conversation": conversation_text})
        print(f"\n[Summary updated: {summary}]\n")
    
    return response

# Test
print(chat("Hi, I'm Alex from New York"))
print()
print(chat("I'm a software engineer"))
print()
print(chat("I love Python and AI"))
print()
print(chat("What do you know about me?"))