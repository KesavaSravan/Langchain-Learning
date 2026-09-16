"""
Module 12: Streaming, Observability & Resilience - Script 02: Custom Callback Handlers
Demonstrates building custom BaseCallbackHandlers to intercept LLM events,
measure inference latency, monitor token generation, and log execution telemetry.
"""

import time
from typing import Any, Dict, List
from langchain_groq import ChatGroq
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage
from langchain_core.outputs import LLMResult
from langchain_core.prompts import PromptTemplate
import os
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

load_dotenv()
console = Console()

class ObservabilityMetricsHandler(BaseCallbackHandler):
    """Custom handler tracking LLM lifecycle, token count, and execution time."""
    
    def __init__(self):
        super().__init__()
        self.start_time = 0
        self.end_time = 0
        self.tokens_streamed = 0
        self.llm_starts = 0
        self.llm_ends = 0
        self.model_name = ""
        
    def on_llm_start(self, serialized: Dict[str, Any], prompts: List[str], **kwargs: Any) -> None:
        self.start_time = time.perf_counter()
        self.llm_starts += 1
        self.tokens_streamed = 0
        self.model_name = kwargs.get("invocation_params", {}).get("model_name", "groq-model")
        console.print(f"[cyan]🚀 [LLM Start] Request sent to model: {self.model_name}[/cyan]")
        
    def on_llm_new_token(self, token: str, **kwargs: Any) -> None:
        self.tokens_streamed += 1
        
    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        self.end_time = time.perf_counter()
        self.llm_ends += 1
        elapsed = self.end_time - self.start_time
        tps = self.tokens_streamed / elapsed if elapsed > 0 else 0
        
        console.print(f"[green]🏁 [LLM End] Completed in {elapsed:.3f}s (~{tps:.1f} tokens/sec)[/green]")

metrics_handler = ObservabilityMetricsHandler()

llm = ChatGroq(
    model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
    temperature=0.3,
    callbacks=[metrics_handler],
    streaming=True
)

prompt = PromptTemplate.from_template("Explain 3 key differences between SQL and NoSQL databases in bullet points.")
chain = prompt | llm

console.print("[bold yellow]Executing chain with custom callback monitoring:[/bold yellow]\n")
result = chain.invoke({}, config={"callbacks": [metrics_handler]})

console.print(f"\n[bold]Output Content:[/bold]\n{result.content}\n")

# Display Summary Table
table = Table(title="Execution Telemetry Summary", show_lines=True)
table.add_column("Metric", style="cyan")
table.add_column("Value", style="green")

elapsed_total = metrics_handler.end_time - metrics_handler.start_time
table.add_row("Model", metrics_handler.model_name or os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"))
table.add_row("Total Latency", f"{elapsed_total:.4f} seconds")
table.add_row("Streamed Tokens", str(metrics_handler.tokens_streamed))
table.add_row("Estimated Speed", f"{(metrics_handler.tokens_streamed / elapsed_total):.1f} tok/s" if elapsed_total > 0 else "N/A")

console.print(table)
