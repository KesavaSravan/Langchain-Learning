from langchain_groq import ChatGroq
from langchain_classic.agents import create_react_agent, AgentExecutor
from langchain_core.prompts import PromptTemplate
from langchain.tools import tool
from dotenv import load_dotenv
import os

load_dotenv()

@tool
def count_files(directory: str) -> str:
    """Count files in a directory. Input: directory path"""
    try:
        files = [f for f in os.listdir(directory) if os.path.isfile(os.path.join(directory, f))]
        return f"Found {len(files)} files"
    except:
        return "Directory not found"

@tool
def get_file_size(filepath: str) -> str:
    """Get file size in bytes. Input: file path"""
    try:
        size = os.path.getsize(filepath)
        return f"File size: {size} bytes"
    except:
        return "File not found"

@tool
def check_file_exists(filepath: str) -> str:
    """Check if file exists. Input: file path"""
    exists = os.path.exists(filepath)
    return f"File exists: {exists}"

tools = [count_files, get_file_size, check_file_exists]

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0)

react_prompt = PromptTemplate.from_template("""
You are a file system assistant.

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

agent = create_react_agent(llm=llm, tools=tools, prompt=react_prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# Test
result = agent_executor.invoke({"input": "How many files are in the current directory?"})
print(result['output'])