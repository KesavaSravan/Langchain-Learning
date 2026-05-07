from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.7)

quiz_template = PromptTemplate(
    input_variables=["subject", "difficulty", "num_questions"],
    
    template="""
You are a quiz generator AI.

Create {num_questions} quiz questions on the subject "{subject}".

Difficulty level: {difficulty}

Rules:
- Generate clear and concise questions
- Mix conceptual and practical questions
- Do not provide answers
- Format as a numbered list
"""
)

prompt = quiz_template.format(
    subject="Python",
    difficulty="Beginner",
    num_questions=5
)

response = llm.invoke(prompt)
print(response.content)