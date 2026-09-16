"""
Module 12: Streaming, Observability & Resilience - Script 04: Fallbacks & Retries
Demonstrates building resilient LLM systems using:
- with_retry() for transient network glitches or rate limits
- with_fallbacks() to seamlessly failover to backup models if primary model fails
"""

from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel

load_dotenv()
console = Console()

console.print(Panel.fit("[bold cyan]🛡️ Production Resilience: Fallbacks & Retries[/bold cyan]", border_style="cyan"))

# 1. Primary Model: Simulating a model that might fail (e.g. non-existent or rate limited)
# For demo, we configure primary with a deliberately invalid model name to trigger fallback
primary_failing_model = ChatGroq(model="invalid-model-name-simulating-outage", temperature=0)

# 2. Backup / Fallback Model: Fast, highly available backup model
fallback_model = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0)

# 3. Attach Fallback to Primary
resilient_model = primary_failing_model.with_fallbacks([fallback_model])

prompt = PromptTemplate.from_template("Provide a 2-sentence summary of what High Availability means in cloud systems.")
resilient_chain = prompt | resilient_model | StrOutputParser()

console.print("[yellow]Attempting to execute chain with failing primary model...[/yellow]")
console.print("[dim]Primary: 'invalid-model-name-simulating-outage' -> Fallback: os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")[/dim]\n")

try:
    result = resilient_chain.invoke({})
    console.print("[bold green]✅ Seamless Failover Succeeded! Response from fallback model:[/bold green]")
    console.print(f"\n{result}")
except Exception as e:
    console.print(f"[bold red]❌ Chain failed entirely:[/bold red] {e}")

# 4. Retry Configuration with with_retry
console.print("\n[bold cyan]Configuring Automatic Retries:[/bold cyan]")
model_with_retries = fallback_model.with_retry(
    stop_after_attempt=3,
    wait_exponential_jitter=True
)

retry_chain = prompt | model_with_retries | StrOutputParser()
output = retry_chain.invoke({})
console.print("[bold green]✓ Request with retry policy executed successfully.[/bold green]")
