from langchain_groq import ChatGroq
from langchain_classic.agents import create_react_agent, AgentExecutor
from langchain_core.prompts import PromptTemplate
from langchain.tools import tool
from langchain_core.messages import HumanMessage, AIMessage
import os
from dotenv import load_dotenv
from rich.console import Console

load_dotenv()
console = Console()

# Tools
@tool
def calculator(expression: str) -> str:
    """Evaluate mathematical expressions. Input: math expression like '5 + 3'"""
    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return str(result)
    except:
        return "Invalid expression"

@tool
def get_length(text: str) -> str:
    """Get the length of text. Input: any text"""
    return str(len(text))

tools = [calculator, get_length]

# Setup agent
llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0)

# Prompt with memory
react_prompt = PromptTemplate.from_template("""
You are a helpful assistant.

You remember previous conversations from chat_history.

If you already know the answer from memory or reasoning,
DO NOT call any tool.
Directly respond with:

Thought: I now know the final answer
Final Answer: <answer>

Available tools:
{tools}

When a tool is needed, use:

Question: {input}
Thought: think
Action: one of [{tool_names}]
Action Input: input
Observation: result
... repeat if needed ...
Thought: I now know the final answer
Final Answer: answer

Previous conversation:
{chat_history}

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

# Chat history
chat_history = []

def chat_with_agent(user_input):
    """Chat with memory"""
    
    # Format history
    history_text = "\n".join([
        f"User: {msg.content}" if isinstance(msg, HumanMessage) else f"Assistant: {msg.content}"
        for msg in chat_history
    ])
    
    # Run agent
    result = agent_executor.invoke({
        "input": user_input,
        "chat_history": history_text
    })
    
    # Update history
    chat_history.append(HumanMessage(content=user_input))
    chat_history.append(AIMessage(content=result['output']))
    
    return result['output']

# Interactive
console.print("\n[bold green]🤖 Agent with Memory[/bold green]")
console.print("[yellow]Ask me anything! Type 'quit' to exit.[/yellow]\n")

while True:
    user_input = console.input("[bold blue]You:[/bold blue] ")
    
    if user_input.lower() in ['quit', 'exit']:
        console.print("\n[bold red]👋 Goodbye![/bold red]")
        break
    
    if not user_input.strip():
        continue
    
    answer = chat_with_agent(user_input)
    console.print(f"[bold green]Agent:[/bold green] {answer}\n")