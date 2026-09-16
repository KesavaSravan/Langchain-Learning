from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
import os
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0.7)

# Production-ready customer support template
support_template = ChatPromptTemplate.from_messages([
    ("system", """
You are a customer support agent for {company_name}.

Guidelines:
- Be empathetic and professional
- Provide clear solutions
- If unsure, offer to escalate to human agent
- Always end with asking if they need more help

Company policies:
{policies}
"""),
    ("human", "{customer_message}")
])

# Use it
messages = support_template.format_messages(
    company_name="TechCorp",
    policies="- 30-day return policy\n- Free shipping over $50\n- 24/7 support",
    customer_message="I received a damaged product. What should I do?"
)

response = llm.invoke(messages)
print(response.content)