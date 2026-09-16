from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
import os
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0.7)

template = ChatPromptTemplate.from_messages([
    ("system", "You are an expert {language} programmer."),
    ("human", """
Create a {difficulty} level code example for: {task}

Requirements:
- Include comments
- Keep it simple and clean
- Add a usage example
""")
])

messages = template.format_messages(
    language="Python",
    task="sort a list",
    difficulty="beginner"
)

response = llm.invoke(messages)
print(response.content)