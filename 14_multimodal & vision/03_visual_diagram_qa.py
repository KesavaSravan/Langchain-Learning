"""
Module 14: Multimodal LLMs & Vision - Script 03: Visual Diagram QA
Demonstrates inspecting technical architecture diagrams, system flowcharts, and charts
using multimodal vision reasoning.
"""

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel

load_dotenv()
console = Console()

console.print(Panel.fit("[bold cyan]📊 Visual Diagram & Technical Chart QA[/bold cyan]", border_style="cyan"))

vision_llm = ChatGroq(
    model="llama-3.2-11b-vision-preview",
    temperature=0.1
)

diagram_url = "https://images.unsplash.com/photo-1551288049-bebda4e38f71?auto=format&fit=crop&w=800&q=80"

questions = [
    "What kind of visual representation (dashboard, chart, diagram) is shown here?",
    "What are the main metrics or trends visible in the visuals?"
]

for q in questions:
    console.print(f"\n[bold yellow]❓ Question:[/bold yellow] {q}")
    msg = HumanMessage(
        content=[
            {"type": "text", "text": q},
            {"type": "image_url", "image_url": {"url": diagram_url}}
        ]
    )
    try:
        ans = vision_llm.invoke([msg])
        console.print(f"[bold green]💬 Answer:[/bold green]\n{ans.content}\n")
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
