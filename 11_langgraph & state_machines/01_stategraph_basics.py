"""
Module 11: LangGraph & State Machines - Script 01: StateGraph Basics
Demonstrates the fundamental building blocks of LangGraph:
- TypedDict State schema
- Node functions modifying state
- Sequential edges between nodes
- START and END entrypoints
"""

from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel

load_dotenv()
console = Console()

# 1. Define Graph State
class EssayState(TypedDict):
    topic: str
    draft: str
    review: str
    final_essay: str

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0.7)

# 2. Define Node Functions
def generate_draft(state: EssayState) -> dict:
    console.print("[cyan]Node 1: Generating Initial Draft...[/cyan]")
    prompt = PromptTemplate.from_template("Write a 3-sentence introductory draft on the topic: {topic}")
    chain = prompt | llm | StrOutputParser()
    draft = chain.invoke({"topic": state["topic"]})
    return {"draft": draft}

def review_draft(state: EssayState) -> dict:
    console.print("[yellow]Node 2: Critic Reviewing Draft...[/yellow]")
    prompt = PromptTemplate.from_template("Review this draft and list 2 suggestions to make it more impactful:\n\n{draft}")
    chain = prompt | llm | StrOutputParser()
    review = chain.invoke({"draft": state["draft"]})
    return {"review": review}

def refine_essay(state: EssayState) -> dict:
    console.print("[green]Node 3: Refining Final Essay...[/green]")
    prompt = PromptTemplate.from_template(
        "Refine this draft incorporating the critic's review into a polished final 3-sentence summary.\n\nDraft: {draft}\nReview: {review}"
    )
    chain = prompt | llm | StrOutputParser()
    final_essay = chain.invoke({"draft": state["draft"], "review": state["review"]})
    return {"final_essay": final_essay}

# 3. Build Graph
workflow = StateGraph(EssayState)

# Add Nodes
workflow.add_node("drafter", generate_draft)
workflow.add_node("reviewer", review_draft)
workflow.add_node("refiner", refine_essay)

# Connect Edges
workflow.add_edge(START, "drafter")
workflow.add_edge("drafter", "reviewer")
workflow.add_edge("reviewer", "refiner")
workflow.add_edge("refiner", END)

# Compile Graph
app = workflow.compile()

console.print(Panel.fit("[bold cyan]LangGraph StateGraph Pipeline[/bold cyan]", border_style="cyan"))

# 4. Execute Graph
initial_input = {"topic": "The Future of AI Hardware and LPUs"}
result = app.invoke(initial_input)

console.print("\n[bold]Initial Draft:[/bold]\n" + result["draft"])
console.print("\n[bold]Critic Review:[/bold]\n" + result["review"])
console.print("\n[bold green]Final Polished Output:[/bold green]\n" + result["final_essay"])
