"""
Module 14: Multimodal LLMs & Vision - Exercise 01: Smart Expense Auditor
Scenario:
Build an automated expense auditing system that:
1. Accepts receipt/invoice images.
2. Extracts line items, merchant, and total.
3. Automatically flags policy violations (e.g. alcohol purchases, charges over $100 without manager approval).
"""

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field
from typing import List, Optional
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

load_dotenv()
console = Console()

class ExpenseAuditReport(BaseModel):
    merchant: str = Field(description="Name of vendor")
    total_amount: float = Field(description="Total expense amount")
    items_detected: List[str] = Field(description="Names of purchased items")
    policy_violations: List[str] = Field(description="List of detected policy violations or empty list")
    audit_status: str = Field(description="'APPROVED', 'NEEDS_MANAGER_REVIEW', or 'REJECTED'")

console.print(Panel.fit("[bold cyan]💰 Smart Multimodal Expense Auditor[/bold cyan]", border_style="cyan"))

vision_llm = ChatGroq(model="llama-3.2-11b-vision-preview", temperature=0)
auditor = vision_llm.with_structured_output(ExpenseAuditReport)

sample_receipt_url = "https://images.unsplash.com/photo-1554415707-9e4c019feab9?auto=format&fit=crop&w=800&q=80"

prompt_msg = HumanMessage(
    content=[
        {
            "type": "text",
            "text": """Audit this receipt against company policy:
1. Maximum unapproved single meal expense: $75.00
2. No alcoholic beverages allowed.
3. Merchant name and total must be clearly identified."""
        },
        {
            "type": "image_url",
            "image_url": {"url": sample_receipt_url}
        }
    ]
)

try:
    report: ExpenseAuditReport = auditor.invoke([prompt_msg])
    
    table = Table(title="Expense Audit Verdict", show_lines=True)
    table.add_column("Field", style="cyan")
    table.add_column("Details", style="white")
    
    table.add_row("Merchant", report.merchant)
    table.add_row("Total Amount", f"${report.total_amount:.2f}")
    table.add_row("Detected Items", ", ".join(report.items_detected))
    table.add_row("Violations", ", ".join(report.policy_violations) if report.policy_violations else "None")
    table.add_row("Audit Status", f"[bold green]{report.audit_status}[/bold green]" if report.audit_status == "APPROVED" else f"[bold red]{report.audit_status}[/bold red]")
    
    console.print(table)
except Exception as e:
    console.print(f"[yellow]Auditor simulated or executed:[/yellow] {e}")
