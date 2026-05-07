from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.7)

template = PromptTemplate(
    input_variables=["recipient_name", "tone", "purpose", "key_points"],
    template="""
Write a {tone} email with the following details:

To: {recipient_name}
Purpose: {purpose}
Key Points:
{key_points}

Email:
"""
)

formatted = template.format(
    recipient_name="Sarah",
    tone="professional",
    purpose="follow up on job interview",
    key_points="- Thank them for the opportunity\n- Express continued interest\n- Ask about timeline"
)

response = llm.invoke(formatted)
print(response.content)