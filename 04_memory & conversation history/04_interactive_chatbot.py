from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv
from rich.console import Console

load_dotenv()
console = Console()

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0.7)

# Create prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a friendly and helpful AI assistant.
    
Your personality:
- Friendly and conversational
- Remember details from the conversation
- Ask follow-up questions when appropriate
- Keep responses concise (2-3 sentences unless asked for more)
"""),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}")
])

# Create chain
chain = prompt | llm | StrOutputParser()

# Store history
chat_history = []

def chat(user_input):
    """Send message and get response"""
    response = chain.invoke({
        "chat_history": chat_history,
        "input": user_input
    })
    
    # Update history
    chat_history.append(HumanMessage(content=user_input))
    chat_history.append(AIMessage(content=response))
    
    return response

def main():
    """Main chat loop"""
    console.print("\n[bold green]🤖 AI Chatbot Started![/bold green]")
    console.print("[yellow]Type 'exit', 'quit', or 'bye' to end[/yellow]")
    console.print("[yellow]Type 'history' to see conversation history[/yellow]")
    console.print("[yellow]Type 'clear' to clear history[/yellow]\n")
    
    while True:
        # Get user input
        user_input = console.input("[bold blue]You:[/bold blue] ")
        
        # Handle commands
        if user_input.lower() in ['exit', 'quit', 'bye']:
            console.print("\n[bold red]👋 Goodbye![/bold red]")
            break
        
        if user_input.lower() == 'history':
            console.print("\n[bold cyan]=== Conversation History ===[/bold cyan]")
            for i, msg in enumerate(chat_history, 1):
                console.print(f"{i}. {msg.type}: {msg.content}")
            print()
            continue
        
        if user_input.lower() == 'clear':
            chat_history.clear()
            console.print("[yellow]History cleared![/yellow]\n")
            continue
        
        if not user_input.strip():
            continue
        
        # Get AI response
        console.print("[dim]AI: Thinking...[/dim]", end="\r")
        response = chat(user_input)
        console.print(f"[bold green]AI:[/bold green] {response}\n")

if __name__ == "__main__":
    main()