from langchain_groq import ChatGroq
from langchain_classic.agents import create_react_agent, AgentExecutor
from langchain_core.prompts import PromptTemplate
from langchain.tools import tool
import os
from dotenv import load_dotenv

load_dotenv()

# Single-input tools
@tool
def multiply(inputs: str) -> str:
    """Multiply two numbers. Input format: 'a,b' """
    a, b = map(float, inputs.split(","))
    return str(a * b)


@tool
def add(inputs: str) -> str:
    """Add two numbers. Input format: 'a,b' """
    a, b = map(float, inputs.split(","))
    return str(a + b)


@tool
def divide(inputs: str) -> str:
    """Divide two numbers. Input format: 'a,b' """
    a, b = map(float, inputs.split(","))
    if b == 0:
        return "Division by zero"
    return str(a / b)


tools = [multiply, add, divide]

llm = ChatGroq(
    model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
    temperature=0
)

prompt = PromptTemplate.from_template("""
You are a math assistant.

You have access to these tools:
{tools}

Use EXACTLY this format:

Question: the question
Thought: reasoning
Action: one of [{tool_names}]
Action Input: comma-separated numbers only
Observation: tool output
Thought: I know the answer
Final Answer: answer

Question: {input}

{agent_scratchpad}
""")

agent = create_react_agent(
    llm=llm,
    tools=tools,
    prompt=prompt
)

executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    handle_parsing_errors=True
)

questions = [
    "What is 15 multiplied by 7?",
    "Add 234 and 567",
    "What is 45 plus 23, then multiply the result by 2?"
]

for q in questions:
    print("\nQ:", q)
    result = executor.invoke({"input": q})
    print("A:", result["output"])