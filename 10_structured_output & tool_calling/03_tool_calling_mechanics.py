"""
Module 10: Structured Output & Tool Calling - Script 03: Tool Calling Mechanics
Demonstrates native Tool Calling mechanics:
1. Defining Python functions with @tool.
2. Binding tools to LLM via .bind_tools().
3. Inspecting model tool_calls in AIMessage.
4. Invoking the tool and returning ToolMessage to the model for the final response.
"""

from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
import os
from dotenv import load_dotenv
from rich.console import Console

load_dotenv()
console = Console()

# 1. Define tools with strict type hints and docstrings
@tool
def get_stock_price(ticker: str) -> str:
    """Fetch real-time stock price for a given ticker symbol.
    Args:
        ticker: The stock symbol, e.g. AAPL, NVDA, GOOGL.
    """
    mock_prices = {
        "AAPL": "Apple Inc. (AAPL) is currently trading at $234.50 USD (+1.2%).",
        "NVDA": "NVIDIA Corp. (NVDA) is currently trading at $138.80 USD (+3.5%).",
        "GOOGL": "Alphabet Inc. (GOOGL) is currently trading at $182.10 USD (+0.8%)."
    }
    return mock_prices.get(ticker.upper(), f"Error: Ticker '{ticker}' not found in stock database.")

@tool
def convert_currency(amount: float, from_curr: str, to_curr: str) -> str:
    """Convert monetary amounts between currencies.
    Args:
        amount: The number of units to convert.
        from_curr: The base currency code (e.g. USD, EUR, INR).
        to_curr: The target currency code (e.g. EUR, INR, GBP).
    """
    rates_to_usd = {"USD": 1.0, "EUR": 1.08, "GBP": 1.28, "INR": 0.012}
    if from_curr.upper() in rates_to_usd and to_curr.upper() in rates_to_usd:
        usd_val = amount * rates_to_usd[from_curr.upper()]
        converted = usd_val / rates_to_usd[to_curr.upper()]
        return f"{amount} {from_curr.upper()} is equal to {converted:.2f} {to_curr.upper()}"
    return "Unsupported currency conversion."

tools = [get_stock_price, convert_currency]
tools_by_name = {t.name: t for t in tools}

# 2. Bind tools to Groq LLM
llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0)
llm_with_tools = llm.bind_tools(tools)

# 3. User Query requiring tool invocation
query = "What is the current stock price of NVDA and how much is 500 USD in EUR?"
messages = [HumanMessage(content=query)]

console.print(f"[bold yellow]❓ User Query:[/bold yellow] {query}\n")

# 4. First LLM Call (Generates Tool Calls)
ai_msg = llm_with_tools.invoke(messages)
messages.append(ai_msg)

console.print("[bold cyan]🤖 AI Decision / Tool Calls Generated:[/bold cyan]")
for tc in ai_msg.tool_calls:
    console.print(f" - Tool: [bold green]{tc['name']}[/bold green] | Args: [yellow]{tc['args']}[/yellow]")

# 5. Execute each tool call and construct ToolMessages
for tc in ai_msg.tool_calls:
    tool_func = tools_by_name[tc['name']]
    observation = tool_func.invoke(tc['args'])
    console.print(f"   [dim]→ Executed {tc['name']} Result:[/dim] {observation}")
    messages.append(ToolMessage(content=str(observation), tool_call_id=tc['id']))

# 6. Final LLM Call (Synthesizes Tool Results into Answer)
final_response = llm_with_tools.invoke(messages)
console.print(f"\n[bold green]💬 Final Synthesized Answer:[/bold green]\n{final_response.content}")
