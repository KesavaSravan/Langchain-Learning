from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
import os
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0.7)

# Create a template with variables
template = """
You are a language translator.
Translate the following word to {language}:

Word: {word}

Translation:
"""

# Create PromptTemplate object
prompt = PromptTemplate(
    input_variables=["language", "word"],
    template=template
)

# Format the prompt with actual values
formatted_prompt = prompt.format(language="Spanish", word="hello")
print("=== Formatted Prompt ===")
print(formatted_prompt)

# Send to LLM
response = llm.invoke(formatted_prompt)
print("\n=== Response ===")
print(response.content)