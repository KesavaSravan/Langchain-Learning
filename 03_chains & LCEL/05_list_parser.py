from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import CommaSeparatedListOutputParser
import os
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0.7)

# Create parser
parser = CommaSeparatedListOutputParser()

# Create prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    ("human", """
List 5 {item_type} as a comma-separated list.
Only return the list, nothing else.

{format_instructions}
""")
])

# Build chain
chain = prompt | llm | parser

# Use it
result = chain.invoke({
    "item_type": "programming languages",
    "format_instructions": parser.get_format_instructions()
})

print("=== Result (Python List) ===")
print(result)
print(f"\nType: {type(result)}")
print(f"\nFirst item: {result[0]}")