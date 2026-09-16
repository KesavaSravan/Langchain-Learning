"""
Module 10: Structured Output & Tool Calling - Script 02: Entity Extraction
Demonstrates extracting multiple nested real-world entities (people, companies, monetary transactions, dates)
from unformatted enterprise news articles or emails.
"""

from langchain_groq import ChatGroq
from pydantic import BaseModel, Field
from typing import List, Optional
import os
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

load_dotenv()
console = Console()

class PersonEntity(BaseModel):
    name: str = Field(description="Full name of the individual")
    role: Optional[str] = Field(description="Title or role in the organization")

class CompanyEntity(BaseModel):
    name: str = Field(description="Company or organization name")
    headquarters: Optional[str] = Field(description="Location of company headquarters if mentioned")

class DealEvent(BaseModel):
    acquirer: str = Field(description="The entity making the acquisition or investment")
    target: str = Field(description="The target entity being acquired or invested in")
    deal_amount: Optional[str] = Field(description="Monetary value of the deal")
    currency: Optional[str] = Field(description="Currency symbol or code (e.g. USD, EUR)")
    date_announced: Optional[str] = Field(description="Date or timeframe mentioned")

class ExtractedFinancialIntelligence(BaseModel):
    people: List[PersonEntity] = Field(description="List of key persons mentioned")
    companies: List[CompanyEntity] = Field(description="List of companies mentioned")
    deals: List[DealEvent] = Field(description="List of M&A or funding deals")

raw_article = """
San Francisco, CA — On March 14, 2026, NexusTech Inc., led by Chief Executive Officer Sarah Jenkins, 
officially acquired the artificial intelligence startup DataVibe for $450 million in cash and stock.
DataVibe's founder and CTO, Dr. Robert Chen, will join NexusTech as Senior Vice President of Applied AI.
Both companies are based in San Francisco, with NexusTech planning to integrate DataVibe's real-time 
analytics engine into its cloud platform by Q3 2026.
"""

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0)
extractor = llm.with_structured_output(ExtractedFinancialIntelligence)

console.print("[bold cyan]📰 Raw Text Input:[/bold cyan]")
console.print(f"[dim]{raw_article.strip()}[/dim]\n")

result: ExtractedFinancialIntelligence = extractor.invoke(raw_article)

# Display People
p_table = Table(title="Extracted People", show_lines=True)
p_table.add_column("Name", style="green")
p_table.add_column("Role", style="cyan")
for p in result.people:
    p_table.add_row(p.name, p.role or "N/A")
console.print(p_table)

# Display Deals
d_table = Table(title="Extracted Deals & Transactions", show_lines=True)
d_table.add_column("Acquirer", style="yellow")
d_table.add_column("Target", style="magenta")
d_table.add_column("Amount", style="green")
d_table.add_column("Date", style="white")
for d in result.deals:
    d_table.add_row(d.acquirer, d.target, d.deal_amount or "Undisclosed", d.date_announced or "N/A")
console.print(d_table)
