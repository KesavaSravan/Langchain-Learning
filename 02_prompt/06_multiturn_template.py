from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.7)

# Template with conversation history
template = ChatPromptTemplate.from_messages([
    ("system", "You are a {personality} assistant."),
    ("human", "Hi, my name is {name}"),
    ("ai", "Hello {name}! Nice to meet you!"),
    ("human", "{question}")
])

# Use it
messages = template.format_messages(
    personality="friendly and helpful",
    name="Alex",
    question="What's my name?"
)

response = llm.invoke(messages)
print(response.content)
# Output: "Your name is Alex!"