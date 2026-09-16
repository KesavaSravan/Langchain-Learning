from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
import os
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0.7)

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a professional chef."),
    ("human", """
Create a recipe using these ingredients: {ingredients}

Return JSON with:
- name: dish name
- ingredients: list of ingredients with quantities
- steps: list of cooking steps
- cook_time: total time in minutes

Only return valid JSON.
""")
])

chain = prompt | llm | JsonOutputParser()

result = chain.invoke({
    "ingredients": "chicken, tomatoes, pasta, garlic"
})

print(f"Recipe: {result['name']}")
print(f"Cook time: {result['cook_time']} minutes")
print(f"\nIngredients:")
for ing in result['ingredients']:
    print(f"  - {ing}")
print(f"\nSteps:")
for i, step in enumerate(result['steps'], 1):
    print(f"  {i}. {step}")