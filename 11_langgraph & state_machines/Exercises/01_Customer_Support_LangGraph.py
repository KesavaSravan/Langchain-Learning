"""
Module 11: LangGraph & State Machines - Exercise 01: Multi-Tier Support Graph
Scenario:
Build a multi-tiered Customer Support workflow graph:
1. Tier 1 Bot: Resolves simple FAQs (returns immediately).
2. Tier 2 Specialist: Troubleshoots complex technical questions.
3. Human Escalation Checkpoint: If sentiment is angry or refund is > $500, interrupts for Human Agent review.
"""

from typing import TypedDict, Literal
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel, Field
import os
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel

load_dotenv()
console = Console()

class TriageDecision(BaseModel):
    tier: Literal["tier1_faq", "tier2_tech", "human_escalation"] = Field(
        description="Route to 'tier1_faq' for common questions, 'tier2_tech' for deep bug fixes, or 'human_escalation' for angry users/refunds"
    )
    sentiment: str = Field(description="'calm', 'frustrated', or 'angry'")

class SupportState(TypedDict):
    ticket_id: str
    user_query: str
    tier: str
    response: str
    human_approved: bool

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0)
triage_llm = llm.with_structured_output(TriageDecision)

# Node 1: Triage
def triage_node(state: SupportState) -> dict:
    decision: TriageDecision = triage_llm.invoke(f"Analyze ticket: {state['user_query']}")
    console.print(f"[cyan]Triage Decision: Routed to [bold]{decision.tier}[/bold] (User Sentiment: {decision.sentiment})[/cyan]")
    return {"tier": decision.tier}

# Node 2: Tier 1 FAQ
def tier1_faq_node(state: SupportState) -> dict:
    prompt = PromptTemplate.from_template("Provide a friendly standard FAQ response to: {query}")
    answer = (prompt | llm | StrOutputParser()).invoke({"query": state["user_query"]})
    return {"response": f"[Tier 1 Auto-Reply]: {answer}"}

# Node 3: Tier 2 Tech
def tier2_tech_node(state: SupportState) -> dict:
    prompt = PromptTemplate.from_template("Provide an advanced technical diagnostic response to: {query}")
    answer = (prompt | llm | StrOutputParser()).invoke({"query": state["user_query"]})
    return {"response": f"[Tier 2 Engineering]: {answer}"}

# Node 4: Human Escalation
def human_escalation_node(state: SupportState) -> dict:
    if state.get("human_approved"):
        return {"response": f"[Human Manager Override]: Approved special concession for ticket {state['ticket_id']}."}
    return {"response": "[System]: Ticket queued for priority human supervisor review."}

# Build graph
builder = StateGraph(SupportState)
builder.add_node("triage", triage_node)
builder.add_node("tier1_faq", tier1_faq_node)
builder.add_node("tier2_tech", tier2_tech_node)
builder.add_node("human_escalation", human_escalation_node)

builder.add_edge(START, "triage")

builder.add_conditional_edges(
    "triage",
    lambda state: state["tier"],
    {
        "tier1_faq": "tier1_faq",
        "tier2_tech": "tier2_tech",
        "human_escalation": "human_escalation"
    }
)

builder.add_edge("tier1_faq", END)
builder.add_edge("tier2_tech", END)
builder.add_edge("human_escalation", END)

checkpointer = MemorySaver()
app = builder.compile(checkpointer=checkpointer, interrupt_before=["human_escalation"])

console.print(Panel.fit("[bold cyan]🎧 Multi-Tier Support LangGraph[/bold cyan]", border_style="cyan"))

# Test automated flow
ticket1 = {"ticket_id": "TCK-101", "user_query": "How do I reset my password?", "tier": "", "response": "", "human_approved": False}
res1 = app.invoke(ticket1, config={"configurable": {"thread_id": "thread_101"}})
console.print(f"[green]Result 1:[/green] {res1['response']}\n")

# Test escalation flow requiring human approval
ticket2 = {"ticket_id": "TCK-999", "user_query": "I AM FURIOUS! You overcharged me $2,000 and I demand an immediate full refund right now!", "tier": "", "response": "", "human_approved": False}
config2 = {"configurable": {"thread_id": "thread_999"}}

app.invoke(ticket2, config=config2)
st = app.get_state(config2)
console.print(f"[bold red]⚠️ Escalation Triggered! Next node: {st.next}[/bold red]")

# Manager approves
app.update_state(config2, {"human_approved": True})
res2 = app.invoke(None, config=config2)
console.print(f"[bold green]Resolved after Human Review:[/bold green] {res2['response']}")
