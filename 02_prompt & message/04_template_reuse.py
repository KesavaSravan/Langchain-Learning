from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
import os
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0.7)

# Create a reusable code explanation template
template = PromptTemplate(
    input_variables=["language", "concept"],
    template="""
You are an expert {language} programmer.
Explain the concept of {concept} in {language}.
Include a simple code example.
Keep it under 100 words.
"""
)

# Use the same template for different questions
questions = [
    {"language": "Python", "concept": "list comprehension"},
    {"language": "Python", "concept": "decorators"},
    {"language": "JavaScript", "concept": "promises"},
]

for q in questions:
    print(f"\n{'='*60}")
    print(f"Question: Explain {q['concept']} in {q['language']}")
    print('='*60)
    
    formatted = template.format(**q)  # ** unpacks the dictionary
    response = llm.invoke(formatted)
    print(response.content)