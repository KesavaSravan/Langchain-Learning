"""
Module 14: Multimodal LLMs & Vision - Script 02: Receipt & Document OCR Extractor
Demonstrates extracting structured financial receipts and invoices from images
into strongly-typed Pydantic schemas.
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

class ReceiptItem(BaseModel):
    item_name: str = Field(description="Name or description of product/service")
    quantity: int = Field(description="Quantity purchased", default=1)
    price_per_unit: float = Field(description="Price per unit")
    total_price: float = Field(description="Total price for this line item")

class ExtractedReceipt(BaseModel):
    merchant_name: str = Field(description="Name of the store or restaurant")
    transaction_date: Optional[str] = Field(description="Date of transaction")
    items: List[ReceiptItem] = Field(description="Line items purchased")
    subtotal: Optional[float] = Field(description="Subtotal amount before tax")
    tax_amount: Optional[float] = Field(description="Tax amount")
    grand_total: float = Field(description="Final total amount charged")
    payment_method: Optional[str] = Field(description="Payment method e.g. Visa, Cash")

console.print(Panel.fit("[bold cyan]🧾 Vision Receipt OCR & Structured Extraction[/bold cyan]", border_style="cyan"))

# Groq Vision Model
vision_llm = ChatGroq(
    model="llama-3.2-11b-vision-preview",
    temperature=0
)

structured_vision_llm = vision_llm.with_structured_output(ExtractedReceipt)

# Sample receipt image URL
receipt_url = "https://images.unsplash.com/photo-1554415707-9e4c019feab9?auto=format&fit=crop&w=800&q=80"

console.print(f"[yellow]Extracting structured receipt data from:[/yellow] [dim]{receipt_url}[/dim]\n")

msg = HumanMessage(
    content=[
        {
            "type": "text",
            "text": "Extract the merchant name, date, items, tax, and total amount from this receipt image."
        },
        {
            "type": "image_url",
            "image_url": {"url": receipt_url}
        }
    ]
)

try:
    receipt_data: ExtractedReceipt = structured_vision_llm.invoke([msg])
    
    console.print(f"[bold green]Merchant:[/bold green] {receipt_data.merchant_name}")
    console.print(f"[bold cyan]Date:[/bold cyan] {receipt_data.transaction_date or 'N/A'}")
    console.print(f"[bold yellow]Total:[/bold yellow] ${receipt_data.grand_total:.2f}")
    
    table = Table(title="Line Items Extracted", show_lines=True)
    table.add_column("Item", style="white")
    table.add_column("Qty", justify="center", style="cyan")
    table.add_column("Unit Price", justify="right", style="yellow")
    table.add_column("Total", justify="right", style="green")
    
    for it in receipt_data.items:
        table.add_row(it.item_name, str(it.quantity), f"${it.price_per_unit:.2f}", f"${it.total_price:.2f}")
        
    console.print(table)
except Exception as e:
    console.print(f"[bold red]Extraction completed or mock demo:[/bold red] {e}")
