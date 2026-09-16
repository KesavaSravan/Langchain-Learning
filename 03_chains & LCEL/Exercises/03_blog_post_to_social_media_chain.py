from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
import os
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0.7)

# Step 1: Write blog post
blog_prompt = ChatPromptTemplate.from_template(
    "Write a 200-word blog post about {topic}"
)

# Step 2: Create Twitter thread
twitter_prompt = ChatPromptTemplate.from_template(
    "Convert this blog post into a 5-tweet thread:\n\n{blog_post}"
)

# Step 3: Create LinkedIn post
linkedin_prompt = ChatPromptTemplate.from_template(
    "Convert this blog post into a professional LinkedIn post:\n\n{blog_post}"
)

# Build chains
blog_chain = blog_prompt | llm | StrOutputParser()

content_pipeline = RunnableParallel(
    blog_post=blog_chain,

    twitter=(
        {"blog_post": blog_chain}
        | twitter_prompt
        | llm
        | StrOutputParser()
    ),

    linkedin=(
        {"blog_post": blog_chain}
        | linkedin_prompt
        | llm
        | StrOutputParser()
    )
)
# This would return all three formats at once!  
result = content_pipeline.invoke({"topic": "Python programming tips"})
print("=== Blog Post ===")
print(result["blog_post"])
print("\n=== Twitter Thread ===")
print(result["twitter"])
print("\n=== LinkedIn Post ===")
print(result["linkedin"])
