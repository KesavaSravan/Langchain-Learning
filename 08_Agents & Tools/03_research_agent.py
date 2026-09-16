from langchain_groq import ChatGroq
from langchain_classic.agents import Tool, create_react_agent, AgentExecutor
from langchain_core.prompts import PromptTemplate
import os
from dotenv import load_dotenv
import datetime

load_dotenv()

# Tool 1: Current time
def get_current_time(dummy: str = "") -> str:
    """Get current date and time"""
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# Tool 2: Word counter
def count_words_in_text(text: str) -> str:
    """Count words in given text"""
    return str(len(text.split()))

# Tool 3: Character counter
def count_chars(text: str) -> str:
    """Count characters in text"""
    return str(len(text))

# Tool 4: Simple fact lookup (mock)
def lookup_fact(query: str) -> str:
    """Look up simple facts (mock database)"""
    facts = {
        "python": "Python is a high-level programming language created by Guido van Rossum in 1991.",
        "langchain": "LangChain is a framework for developing applications powered by language models.",
        "ai": "Artificial Intelligence is the simulation of human intelligence by machines.",
        "groq": "Groq provides ultra-fast LLM inference with custom hardware."
    }
    
    query_lower = query.lower()
    for key, value in facts.items():
        if key in query_lower:
            return value
    
    return "No information found for this query."

# Create tools
tools = [
    Tool(
        name="GetCurrentTime",
        func=get_current_time,
        description="Gets the current date and time. No input needed."
    ),
    Tool(
        name="CountWords",
        func=count_words_in_text,
        description="Counts words in a text. Input: the text to analyze."
    ),
    Tool(
        name="CountCharacters",
        func=count_chars,
        description="Counts characters in text. Input: the text to analyze."
    ),
    Tool(
        name="LookupFact",
        func=lookup_fact,
        description="Looks up facts about Python, LangChain, AI, or Groq. Input: what to look up."
    )
]

# Setup agent
llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0)

react_prompt = PromptTemplate.from_template("""
You are a helpful research assistant with access to various tools.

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
    handle_parsing_errors=True,
    max_iterations=5
)

# Test
print("🤖 Research Assistant Agent\n")
print("="*60)

questions = [
    "What time is it?",
    "Tell me about Python and count how many words are in your explanation",
    "What is LangChain?",
    "How many characters are in the word 'artificial intelligence'?"
]

for question in questions:
    print(f"\n❓ {question}")
    try:
        result = agent_executor.invoke({"input": question})
        print(f"💬 {result['output']}\n")
    except Exception as e:
        print(f"❌ Error: {e}\n")
    print("-"*60)