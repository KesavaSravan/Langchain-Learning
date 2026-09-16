"""
Module 11: LangGraph & State Machines - Script 03: ReAct Agent Graph
Demonstrates building an autonomous ReAct loop using LangGraph:
- Using MessagesState / Annotated[list, add_messages] for message history accumulation
- Binding tools to ChatGroq
- Routing conditionally between the 'agent' node and 'tools' node (ToolNode)
"""

from typing import Annotated, Sequence
from typing_extensions import TypedDict
from langchain_groq import ChatGroq
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
import os
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel

load_dotenv()
console = Console()

# 1. Define tools
@tool
def calculate_compound_interest(principal: float, rate_percent: float, years: int) -> str:
    """Calculate compound interest total balance and total interest earned.
    Args:
        principal: Starting amount in dollars.
        rate_percent: Annual interest rate in percent (e.g. 7.5 for 7.5%).
        years: Number of years to compound annually.
    """
    total = principal * ((1 + (rate_percent / 100)) ** years)
    interest_earned = total - principal
    return f"After {years} years at {rate_percent}%: Total = ${total:,.2f} (Interest Earned = ${interest_earned:,.2f})"

@tool
def get_company_revenue(company: str) -> str:
    """Get the latest reported annual revenue for a tech company."""
    data = {
        "apple": "$383 Billion USD (FY 2023)",
        "microsoft": "$211 Billion USD (FY 2023)",
        "nvidia": "$60.9 Billion USD (FY 2024)"
    }
    return data.get(company.lower(), f"Revenue data for '{company}' not found.")

tools = [calculate_compound_interest, get_company_revenue]

# 2. Define Agent State with add_messages reducer
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

# 3. Model & Node Functions
llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0)
model_with_tools = llm.bind_tools(tools)

def call_model(state: AgentState) -> dict:
    messages = state["messages"]
    response = model_with_tools.invoke(messages)
    return {"messages": [response]}

# 4. Construct LangGraph
workflow = StateGraph(AgentState)

# Add Agent node and Prebuilt ToolNode
workflow.add_node("agent", call_model)
workflow.add_node("tools", ToolNode(tools))

# Edges
workflow.add_edge(START, "agent")

# tools_condition automatically checks if agent returned tool_calls:
# if yes -> routes to 'tools'
# if no -> routes to END
workflow.add_conditional_edges("agent", tools_condition)
workflow.add_edge("tools", "agent")

agent_graph = workflow.compile()

console.print(Panel.fit("[bold cyan]LangGraph ReAct Loop Agent[/bold cyan]", border_style="cyan"))

# Test query requiring tool reasoning
query = "If I invest $10,000 at 8% annual return for 5 years, how much will I have? Also, what was NVIDIA's revenue?"
console.print(f"[bold yellow]Question:[/bold yellow] {query}\n")

inputs = {"messages": [HumanMessage(content=query)]}
for step in agent_graph.stream(inputs, stream_mode="values"):
    latest_message = step["messages"][-1]
    if latest_message.type == "ai" and not latest_message.tool_calls:
        console.print(f"\n[bold green]Final Answer:[/bold green]\n{latest_message.content}")
    elif latest_message.type == "tool":
        console.print(f"  [dim]🔧 Tool Output ({latest_message.name}): {latest_message.content}[/dim]")
