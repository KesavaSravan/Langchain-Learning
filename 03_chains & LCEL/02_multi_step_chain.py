from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0.7)

# Chain 1: Generate a story idea
idea_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a creative writer."),
    ("human", "Generate a one-sentence story idea about {topic}")
])

# Chain 2: Expand the idea
expand_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a creative writer."),
    ("human", "Expand this story idea into a 3-sentence plot:\n\n{idea}")
])

# Build the chains
idea_chain = idea_prompt | llm | StrOutputParser()
expand_chain = expand_prompt | llm | StrOutputParser()

# Execute step by step
print("=== Step 1: Generate Idea ===")
idea = idea_chain.invoke({"topic": "time travel"})
print(idea)

print("\n=== Step 2: Expand Idea ===")
plot = expand_chain.invoke({"idea": idea})
print(plot)