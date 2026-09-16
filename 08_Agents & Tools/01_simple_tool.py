from langchain_groq import ChatGroq
from langchain_classic.agents import Tool, create_react_agent, AgentExecutor
from langchain_core.prompts import PromptTemplate
import os
from dotenv import load_dotenv

load_dotenv()

# Create a simple calculator function
def calculator(expression: str) -> str:
    """Safely evaluate math expressions"""
    try:
        # Using eval safely (only for demo - use safer methods in production!)
        result = eval(expression, {"__builtins__": {}}, {})
        return f"Result: {result}"
    except Exception as e:
        return f"Error: {str(e)}"

# Create tool
calculator_tool = Tool(
    name="Calculator",
    func=calculator,
    description="""
    Useful for performing mathematical calculations.
    Input should be a valid mathematical expression like '25 * 4' or '100 / 3'.
    """
)

# Initialize LLM
llm = ChatGroq(
    model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
    temperature=0  # Low temp for reasoning
)

# Create ReAct prompt
react_prompt = PromptTemplate.from_template("""
Answer the following question using tools if needed.

You have access to the following tools:
{tools}

Use this format:

Question: the input question
Thought: think about what to do
Action: the tool to use (must be one of [{tool_names}])
Action Input: the input to the tool
Observation: the result of the tool
... (repeat Thought/Action/Observation as needed)
Thought: I now know the final answer
Final Answer: the final answer to the question

Question: {input}

{agent_scratchpad}
""")

# Create agent
agent = create_react_agent(
    llm=llm,
    tools=[calculator_tool],
    prompt=react_prompt
)

# Create agent executor
agent_executor = AgentExecutor(
    agent=agent,
    tools=[calculator_tool],
    verbose=True,  # Show reasoning steps
    handle_parsing_errors=True
)

# Test the agent
print("🤖 Testing Calculator Agent\n")
print("="*60)

questions = [
    "What is 25 multiplied by 4?",
    "Calculate 157 + 392",
    "What is 1000 divided by 7? Round to 2 decimals."
]

for question in questions:
    print(f"\n❓ Question: {question}")
    result = agent_executor.invoke({"input": question})
    print(f"💬 Answer: {result['output']}\n")
    print("-"*60)