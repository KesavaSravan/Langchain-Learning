from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.7)

# Step 1: Generate outline
outline_prompt = ChatPromptTemplate.from_template(
    "Create a 3-section outline for a blog post about {topic}. Just list the sections."
)

# Step 2: Expand to full post
expand_prompt = ChatPromptTemplate.from_template("""
Write a complete blog post with these sections:

{outline}

Make it informative and engaging. Use markdown formatting.
""")

# Build chain
blog_chain = (
    {"outline": outline_prompt | llm | StrOutputParser()}
    | expand_prompt
    | llm
    | StrOutputParser()
)

# Generate blog post
result = blog_chain.invoke({"topic": "Python programming tips"})
print(result)