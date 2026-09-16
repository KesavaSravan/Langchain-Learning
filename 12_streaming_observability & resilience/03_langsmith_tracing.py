"""
Module 12: Streaming, Observability & Resilience - Script 03: LangSmith Tracing
Demonstrates how to instrument LangChain applications with LangSmith tracing.
Provides full end-to-end lineage, token cost tracking, prompt debugging, and execution trees.
"""

import os
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel

load_dotenv()
console = Console()

console.print(Panel.fit("[bold cyan]🔍 LangSmith Tracing & Telemetry Setup[/bold cyan]", border_style="cyan"))

# To enable LangSmith, these environment variables can be set in your .env:
# LANGSMITH_TRACING=true
# LANGSMITH_ENDPOINT="https://api.smith.langchain.com"
# LANGSMITH_API_KEY="your_langsmith_key"
# LANGSMITH_PROJECT="langchain-learning-groq"

# Check if LangSmith credentials exist
has_langsmith = bool(os.getenv("LANGSMITH_API_KEY"))

if has_langsmith:
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_PROJECT"] = os.getenv("LANGSMITH_PROJECT", "langchain-learning-groq")
    console.print("[bold green]✓ LangSmith Tracing is ENABLED and ACTIVE![/bold green]")
else:
    console.print("[yellow]ℹ️ Note: LANGSMITH_API_KEY is not set in .env. Running locally with simulated tracing metadata.[/yellow]")

# Initialize LLM
llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0)

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an AI Architecture Consultant. Provide architectural guidance."),
    ("human", "What are 2 advantages of using LangSmith over generic logging?")
])

chain = prompt | llm | StrOutputParser()

# Pass rich tracing metadata and tags via RunnableConfig
run_config = {
    "run_name": "Architecture_Consultation_Run",
    "tags": ["production", "groq", "llama-3.3-70b", "educational"],
    "metadata": {
        "user_tier": "enterprise",
        "session_id": "sess_89412",
        "environment": "staging"
    }
}

console.print("\n[bold cyan]Invoking Chain with Custom Tracing Tags & Metadata...[/bold cyan]")
response = chain.invoke({}, config=run_config)

console.print(f"\n[bold green]Response:[/bold green]\n{response}")
console.print("\n[dim]All inputs, outputs, latency, tokens, and metadata tags are logged to your LangSmith project dashboard.[/dim]")
