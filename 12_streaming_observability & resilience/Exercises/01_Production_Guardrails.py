"""
Module 12: Streaming, Observability & Resilience - Exercise 01: Production Guardrails & Telemetry
Scenario:
Build a mission-critical AI query gateway that:
1. Employs real-time streaming with Rich Live display.
2. Tracks token metrics and latency using custom callback telemetry.
3. Automatically falls back to a secondary model on error.
"""

import sys
import time
from typing import Any, Dict, List
from langchain_groq import ChatGroq
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

load_dotenv()
console = Console()

class ProductionMetrics(BaseCallbackHandler):
    def __init__(self):
        super().__init__()
        self.start = 0
        self.duration = 0
        self.tokens = 0
        
    def on_llm_start(self, serialized: Dict[str, Any], prompts: List[str], **kwargs: Any) -> None:
        self.start = time.perf_counter()
        self.tokens = 0
        
    def on_llm_new_token(self, token: str, **kwargs: Any) -> None:
        self.tokens += 1
        sys.stdout.write(token)
        sys.stdout.flush()
        
    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        self.duration = time.perf_counter() - self.start

console.print(Panel.fit("[bold cyan]🛡️ Production AI Gateway & Telemetry[/bold cyan]", border_style="cyan"))

# Setup resilient models
primary = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0.2, streaming=True)
backup = ChatGroq(model="llama-3.1-8b-instant", temperature=0.2, streaming=True)

resilient_llm = primary.with_fallbacks([backup])
metrics = ProductionMetrics()

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a Cloud Reliability Architect. Answer clearly with 3 operational best practices."),
    ("human", "{question}")
])

gateway = prompt | resilient_llm | StrOutputParser()

q = "How should microservices handle database connection pooling and failover under sudden load spikes?"
console.print(f"[bold yellow]Question:[/bold yellow] {q}\n")
console.print("[bold green]Streaming Response:[/bold green]\n")

gateway.invoke({"question": q}, config={"callbacks": [metrics]})

# Telemetry Summary
table = Table(title="\nGateway Telemetry Report", show_lines=True)
table.add_column("Metric", style="cyan")
table.add_column("Value", style="green")

table.add_row("Total Streamed Tokens", str(metrics.tokens))
table.add_row("Execution Latency", f"{metrics.duration:.3f} s")
table.add_row("Throughput", f"{(metrics.tokens / metrics.duration):.1f} tok/s" if metrics.duration > 0 else "N/A")

console.print(table)
