"""
Module 11: LangGraph & State Machines - Script 02: Conditional Routing
Demonstrates dynamic branching using conditional edges (add_conditional_edges)
based on an LLM classification node.
"""

from typing import TypedDict, Literal
from langgraph.graph import StateGraph, START, END
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel, Field
import os
from dotenv import load_dotenv
from rich.console import Console

load_dotenv()
console = Console()

class IntentCategory(BaseModel):
    category: Literal["technical", "billing", "general"] = Field(
        description="Classify the user inquiry as 'technical', 'billing', or 'general'"
    )

class TriageState(TypedDict):
    inquiry: str
    category: str
    response: str

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0)
classifier_llm = llm.with_structured_output(IntentCategory)

# Node 1: Classifier
def classify_inquiry(state: TriageState) -> dict:
    inquiry = state["inquiry"]
    classification = classifier_llm.invoke(f"Classify this customer message: {inquiry}")
    console.print(f"[cyan]Router: Classified as -> [bold]{classification.category.upper()}[/bold][/cyan]")
    return {"category": classification.category}

# Node 2A: Technical Specialist
def handle_technical(state: TriageState) -> dict:
    prompt = PromptTemplate.from_template("You are a Senior Tech Support Engineer. Provide technical troubleshooting for:\n{inquiry}")
    res = (prompt | llm | StrOutputParser()).invoke({"inquiry": state["inquiry"]})
    return {"response": f"[TECHNICAL TEAM]: {res}"}

# Node 2B: Billing Specialist
def handle_billing(state: TriageState) -> dict:
    prompt = PromptTemplate.from_template("You are a Billing Specialist. Explain payment, refund, or invoice procedures for:\n{inquiry}")
    res = (prompt | llm | StrOutputParser()).invoke({"inquiry": state["inquiry"]})
    return {"response": f"[BILLING TEAM]: {res}"}

# Node 2C: General Help
def handle_general(state: TriageState) -> dict:
    prompt = PromptTemplate.from_template("You are a Customer Care Representative. Provide helpful assistance for:\n{inquiry}")
    res = (prompt | llm | StrOutputParser()).invoke({"inquiry": state["inquiry"]})
    return {"response": f"[CUSTOMER CARE]: {res}"}

# Conditional routing function
def route_by_category(state: TriageState) -> str:
    return state["category"]

# Build Graph
builder = StateGraph(TriageState)
builder.add_node("classifier", classify_inquiry)
builder.add_node("technical", handle_technical)
builder.add_node("billing", handle_billing)
builder.add_node("general", handle_general)

builder.add_edge(START, "classifier")

# Add conditional edges
builder.add_conditional_edges(
    "classifier",
    route_by_category,
    {
        "technical": "technical",
        "billing": "billing",
        "general": "general"
    }
)

builder.add_edge("technical", END)
builder.add_edge("billing", END)
builder.add_edge("general", END)

triage_graph = builder.compile()

# Test different customer inquiries
test_queries = [
    "I was charged twice on my credit card for invoice #INV-9901.",
    "My API requests are returning HTTP 504 Gateway Timeout error on the websocket endpoint.",
    "What are your office business hours and where is your HQ located?"
]

for q in test_queries:
    console.print(f"\n[bold yellow]Customer Message:[/bold yellow] {q}")
    out = triage_graph.invoke({"inquiry": q})
    console.print(f"[bold green]Resolution:[/bold green]\n{out['response']}\n")
    console.print("-" * 60)
