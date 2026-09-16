from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0.3)

# Translation template
translate_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert translator."),
    ("human", "Translate this to {target_language}:\n\n{text}")
])

# Grammar check template
grammar_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a grammar expert."),
    ("human", "Check and correct any grammar issues in this {language} text:\n\n{text}")
])

# Build chains
translate_chain = translate_prompt | llm | StrOutputParser()
grammar_chain = grammar_prompt | llm | StrOutputParser()

# Combine
full_chain = (
    {"text": translate_chain, "language": lambda x: x["target_language"]}
    | grammar_prompt
    | llm
    | StrOutputParser()
)

# Use it
result = full_chain.invoke({
    "text": "Hello, how are you today?",
    "target_language": "Spanish"
})

print(result)