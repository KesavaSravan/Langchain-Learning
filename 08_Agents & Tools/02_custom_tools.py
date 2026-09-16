from langchain_groq import ChatGroq
from langchain_classic.agents import Tool, create_react_agent, AgentExecutor
from langchain_core.prompts import PromptTemplate
import os
from dotenv import load_dotenv

load_dotenv()

# Custom tool functions
def reverse_string(text: str) -> str:
    """Reverse a string"""
    return text[::-1]

def count_words(text: str) -> str:
    """Count words in text"""
    words = text.split()
    return f"Word count: {len(words)}"

def to_uppercase(text: str) -> str:
    """Convert text to uppercase"""
    return text.upper()

# Create tools
tools = [
    Tool(
        name="ReverseString",
        func=reverse_string,
        description="Reverses a string. Input: any text string. Output: reversed text."
    ),
    Tool(
        name="CountWords",
        func=count_words,
        description="Counts words in text. Input: any text string. Output: number of words."
    ),
    Tool(
        name="ToUppercase",
        func=to_uppercase,
        description="Converts text to uppercase. Input: any text. Output: UPPERCASE text."
    )
]

# Setup agent
llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0)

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

agent = create_react_agent(llm=llm, tools=tools, prompt=react_prompt)

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    handle_parsing_errors=True
)

# Test
print("🤖 Testing String Tools Agent\n")
print("="*60)

questions = [
    "Reverse the text 'hello world'",
    "How many words are in 'The quick brown fox jumps'?",
    "Convert 'artificial intelligence' to uppercase and then reverse it"
]

for question in questions:
    print(f"\n❓ {question}")
    result = agent_executor.invoke({"input": question})
    print(f"💬 {result['output']}\n")
    print("-"*60)