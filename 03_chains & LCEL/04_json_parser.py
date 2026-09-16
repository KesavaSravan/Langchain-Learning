from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
import os
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0.7)

# Create parser
parser = JsonOutputParser()

# Create prompt with JSON instructions
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Return responses in JSON format."),
    ("human", """
Analyze this programming language: {language}

Return a JSON with these fields:
- name: language name
- difficulty: beginner/intermediate/advanced
- use_cases: list of 3 use cases
- popular: true/false

Only return valid JSON, nothing else.
""")
])

# Build chain
chain = prompt | llm | parser

# Use it
result = chain.invoke({"language": "Java"})

print("=== Result (Python Dict) ===")
print(result)
print(f"\nType: {type(result)}")
print(f"\nDifficulty: {result['difficulty']}")
print(f"Use cases: {result['use_cases']}")