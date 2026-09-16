"""
Module 11: LangGraph & State Machines - Script 05: Human-in-the-Loop
Demonstrates pausing execution before high-risk actions using `interrupt_before`,
allowing a human administrator to inspect state, approve/modify parameters, and resume.
"""

from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from rich.console import Console

load_dotenv()
console = Console()

class PaymentState(TypedDict):
    recipient: str
    amount: float
    currency: str
    reason: str
    status: str
    admin_approved: bool

# Node 1: Plan Payment
def prepare_payment(state: PaymentState) -> dict:
    console.print(f"[cyan]Step 1: Prepared payment request of {state['amount']} {state['currency']} to {state['recipient']}[/cyan]")
    return {"status": "AWAITING_APPROVAL"}

# Node 2: Execute Payment (Sensitive / Dangerous Action)
def execute_payment(state: PaymentState) -> dict:
    if state.get("admin_approved"):
        console.print(f"[bold green]Step 2: Payment of {state['amount']} {state['currency']} to {state['recipient']} EXECUTED successfully![/bold green]")
        return {"status": "COMPLETED"}
    else:
        console.print("[bold red]Step 2: Payment REJECTED by Human Administrator.[/bold red]")
        return {"status": "REJECTED"}

# Build Graph
builder = StateGraph(PaymentState)
builder.add_node("prepare", prepare_payment)
builder.add_node("execute", execute_payment)

builder.add_edge(START, "prepare")
builder.add_edge("prepare", "execute")
builder.add_edge("execute", END)

checkpointer = MemorySaver()

# Interrupt BEFORE execute node
app = builder.compile(
    checkpointer=checkpointer,
    interrupt_before=["execute"]
)

thread_config = {"configurable": {"thread_id": "tx_req_99812"}}

# 1. Run until interruption
console.print("[bold yellow]🚀 Initiating Transfer Request...[/bold yellow]")
init_state = {
    "recipient": "supplier@acmecorp.com",
    "amount": 25000.0,
    "currency": "USD",
    "reason": "Q3 Cloud Server Infrastructure License",
    "admin_approved": False,
    "status": "INITIATED"
}

app.invoke(init_state, config=thread_config)

# 2. Inspect paused state
current_state = app.get_state(thread_config)
console.print("\n[bold magenta]⏸️ Graph Paused at Breakpoint![/bold magenta]")
console.print(f"Next Node to Execute: [yellow]{current_state.next}[/yellow]")
console.print(f"Current State Payload: {current_state.values}\n")

# 3. Simulate Human Admin Approval
console.print("[bold cyan]👤 Human Administrator Action: [green]APPROVING TRANSFER[/green][/bold cyan]")
app.update_state(thread_config, {"admin_approved": True})

# 4. Resume Graph Execution to Completion
console.print("[bold yellow]▶️ Resuming Graph Execution...[/bold yellow]")
final_state = app.invoke(None, config=thread_config)
console.print(f"\n[bold]Final Transaction Status:[/bold] {final_state['status']}")
