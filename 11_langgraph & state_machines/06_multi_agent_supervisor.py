"""
Module 11: LangGraph & State Machines - Script 06: Multi-Agent Supervisor
Demonstrates a multi-agent hierarchical architecture:
- Supervisor Agent delegating subtasks to specialized worker agents (Researcher & Coder)
- Aggregating outputs and deciding when to respond to the user
"""

from typing import TypedDict, Literal, Annotated, Sequence
from langchain_groq import ChatGroq
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
import os
from dotenv import load_dotenv
from rich.console import Console

load_dotenv()
console = Console()

# 1. Define Supervisor Routing Model
class SupervisorDecision(BaseModel):
    next_worker: Literal["researcher", "coder", "FINISH"] = Field(
        description="Choose next specialist worker or 'FINISH' if task is fully resolved"
    )
    instruction_for_worker: str = Field(description="Specific instructions for the chosen worker")

class TeamState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    next_worker: str

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0)
supervisor_llm = llm.with_structured_output(SupervisorDecision)

# 2. Worker 1: Researcher
def researcher_node(state: TeamState) -> dict:
    console.print("[cyan]🔬 Researcher Agent working...[/cyan]")
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an AI Research Scientist. Provide clear technical facts and algorithms."),
        MessagesPlaceholder(variable_name="messages")
    ])
    res = (prompt | llm).invoke({"messages": state["messages"]})
    return {"messages": [AIMessage(content=f"[RESEARCH]: {res.content}")]}

# 3. Worker 2: Coder
def coder_node(state: TeamState) -> dict:
    console.print("[yellow]💻 Python Developer Agent working...[/yellow]")
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a Senior Python Developer. Write clean, production-ready Python code based on the research provided."),
        MessagesPlaceholder(variable_name="messages")
    ])
    res = (prompt | llm).invoke({"messages": state["messages"]})
    return {"messages": [AIMessage(content=f"[CODE]:\n{res.content}")]}

# 4. Supervisor Node
def supervisor_node(state: TeamState) -> dict:
    console.print("[bold magenta]👑 Supervisor assessing progress...[/bold magenta]")
    decision: SupervisorDecision = supervisor_llm.invoke([
        ("system", "You are the project supervisor managing a team consisting of 'researcher' and 'coder'. "
                   "If you need facts/algorithms, call 'researcher'. "
                   "If you need implementation code, call 'coder'. "
                   "If both research and code have been provided or the user request is answered, select 'FINISH'."),
        *state["messages"]
    ])
    console.print(f"   → Supervisor Decision: [bold]{decision.next_worker}[/bold] | Note: {decision.instruction_for_worker}")
    return {"next_worker": decision.next_worker}

# 5. Build Graph
workflow = StateGraph(TeamState)

workflow.add_node("supervisor", supervisor_node)
workflow.add_node("researcher", researcher_node)
workflow.add_node("coder", coder_node)

workflow.add_edge(START, "supervisor")

workflow.add_conditional_edges(
    "supervisor",
    lambda state: state["next_worker"],
    {
        "researcher": "researcher",
        "coder": "coder",
        "FINISH": END
    }
)

workflow.add_edge("researcher", "supervisor")
workflow.add_edge("coder", "supervisor")

app = workflow.compile()

# Run task
task = "Explain the Exponential Backoff algorithm for API rate-limiting and provide a clean Python implementation."
console.print(f"[bold yellow]User Project Goal:[/bold yellow] {task}\n")

final_result = app.invoke({"messages": [HumanMessage(content=task)]})

console.print("\n[bold green]=== Multi-Agent Collaboration Result ===[/bold green]")
for msg in final_result["messages"]:
    if msg.type == "ai":
        console.print(f"\n{msg.content}\n" + "-"*50)
