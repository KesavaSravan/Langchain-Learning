from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
import os
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0.7)

# Step 1: Generate idea
idea_prompt = ChatPromptTemplate.from_template(
    "Generate a one-sentence story idea about {topic}"
)

# Step 2: Expand idea  
expand_prompt = ChatPromptTemplate.from_template(
    "Expand this story idea into a 3-sentence plot:\n\n{idea}"
)

# Build full chain
full_chain = (
    {"idea": idea_prompt | llm | StrOutputParser()}
    | expand_prompt 
    | llm 
    | StrOutputParser()
)

# Execute once - both steps happen automatically!
result = full_chain.invoke({"topic": "time travel"})

print("=== Final Result ===")
print(result)