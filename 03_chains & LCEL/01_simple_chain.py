from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.7)

# Step 1: Create a prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    ("human", "{question}")
])

# Step 2: Create output parser (extracts just the text)
output_parser = StrOutputParser()

# Step 3: Build the chain using LCEL (|)
chain = prompt | llm | output_parser

# Step 4: Use it!
result = chain.invoke({"question": "What is Python?"})

print("=== Result ===")
print(result)
print(f"\n=== Type: {type(result)} ===")
# Output is a string, not an AIMessage object!