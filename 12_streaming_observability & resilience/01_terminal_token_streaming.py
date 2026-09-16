"""
Module 12: Streaming, Observability & Resilience - Script 01: Terminal Token Streaming
Demonstrates real-time token streaming using ChatGroq.
Achieves instant UI feedback with zero perceived latency by rendering tokens as they arrive.
"""

import sys
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel

load_dotenv()
console = Console()

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0.7)

prompt = PromptTemplate.from_template(
    "Write a concise technical explanation of how Quantization (e.g. 4-bit AWQ / GGUF) works in LLMs."
)

chain = prompt | llm | StrOutputParser()

console.print(Panel.fit("[bold cyan]⚡ Real-Time Token Streaming with Groq[/bold cyan]", border_style="cyan"))
console.print("[bold yellow]Generating response with live streaming:[/bold yellow]\n")

token_count = 0

# Stream tokens chunk by chunk
for chunk in chain.stream({}):
    # Print chunk immediately to standard output without buffering
    sys.stdout.write(chunk)
    sys.stdout.flush()
    token_count += 1

console.print(f"\n\n[bold green]✓ Streaming Complete![/bold green] (Chunks received: {token_count})")
