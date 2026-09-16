"""
Module 14: Multimodal LLMs & Vision - Script 01: Image Understanding with Groq Vision
Demonstrates sending images (via public URL or base64 data) to Groq's Vision models:
`llama-3.2-11b-vision-preview` or `llama-3.2-90b-vision-preview`.
"""

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel

load_dotenv()
console = Console()

console.print(Panel.fit("[bold cyan]👁️ Multimodal Vision with Groq Llama 3.2 Vision[/bold cyan]", border_style="cyan"))

# Initialize Groq Vision model
vision_llm = ChatGroq(
    model="llama-3.2-11b-vision-preview",
    temperature=0.2
)

# Sample public image URL
sample_image_url = "https://images.unsplash.com/photo-1579783902614-a3fb3927b675?auto=format&fit=crop&w=800&q=80"

console.print(f"[bold yellow]Analyzing Image from URL:[/bold yellow] [dim]{sample_image_url}[/dim]\n")

# Construct Multimodal HumanMessage
message = HumanMessage(
    content=[
        {
            "type": "text",
            "text": "Describe the contents of this image in detail. What are the key objects, colors, textures, and the overall mood of the scene?"
        },
        {
            "type": "image_url",
            "image_url": {
                "url": sample_image_url
            }
        }
    ]
)

try:
    response = vision_llm.invoke([message])
    console.print(f"[bold green]🖼️ Visual Analysis Output:[/bold green]\n\n{response.content}")
except Exception as e:
    console.print(f"[bold red]Vision call failed (check internet connection or model availability):[/bold red] {e}")
