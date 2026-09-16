from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv
from rich import print as rprint
from rich.console import Console

load_dotenv()
console = Console()

# Initialize Groq
llm = ChatGroq(
    model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
    temperature=0.7,
)

def chat():
    """Interactive chat with Groq's Llama 3.3 70B"""
    console.print("\n[bold green]🚀 Groq AI Assistant Started![/bold green]")
    console.print("[bold cyan]Powered by Llama 3.3 70B (Super Fast!)[/bold cyan]")
    console.print("[yellow]Type 'exit', 'quit', or 'bye' to stop[/yellow]\n")
    
    while True:
        # Get user input
        user_input = console.input("[bold blue]You:[/bold blue] ")
        
        # Exit conditions
        if user_input.lower() in ['exit', 'quit', 'bye']:
            console.print("\n[bold red]👋 Goodbye![/bold red]")
            break
        
        if not user_input.strip():
            continue
        
        # Get AI response
        console.print("[dim]AI: Thinking...[/dim]", end="\r")
        
        import time
        start = time.time()
        response = llm.invoke(user_input)
        elapsed = time.time() - start
        
        console.print(f"[bold green]AI:[/bold green] {response.content}")
        console.print(f"[dim]⚡ Response time: {elapsed:.2f}s[/dim]\n")

if __name__ == "__main__":
    chat()