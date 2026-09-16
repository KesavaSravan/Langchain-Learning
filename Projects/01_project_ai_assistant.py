from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt, IntPrompt
from rich.table import Table
from rich import print
import json
import os
from datetime import datetime

# Load environment variables
load_dotenv()

# Initialize Rich console
console = Console()

# Initialize LLM
llm = ChatGroq(
    model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
    temperature=0.7
)

# =========================
# Prompt Templates
# =========================

code_template = ChatPromptTemplate.from_messages([
    ("system", "You are an expert programmer and coding mentor."),
    ("human", """
Explain this {language} concept clearly:

Concept: {concept}

Include:
- Simple explanation
- Example
- Real-world use case
""")
])

email_template = ChatPromptTemplate.from_messages([
    ("system", "You are a professional email writer."),
    ("human", """
Write a {tone} email.

Recipient: {recipient}
Purpose: {purpose}

Make it professional and clear.
""")
])

qa_template = ChatPromptTemplate.from_messages([
    ("system", "You are a knowledgeable AI assistant."),
    ("human", """
Answer the following question clearly and accurately:

Question: {question}
""")
])

creative_template = ChatPromptTemplate.from_messages([
    ("system", "You are a creative storyteller."),
    ("human", """
Write a short {style} about:

Topic: {topic}

Make it engaging and imaginative.
""")
])

# =========================
# Conversation History
# =========================

history_file = "conversation_history.json"

def load_history():
    if os.path.exists(history_file):
        with open(history_file, "r") as file:
            return json.load(file)
    return []

def save_history(task, user_input, response):
    history = load_history()

    history.append({
        "timestamp": str(datetime.now()),
        "task": task,
        "input": user_input,
        "response": response
    })

    with open(history_file, "w") as file:
        json.dump(history, file, indent=4)

def show_history():
    history = load_history()

    if not history:
        console.print("[bold red]No conversation history found.[/bold red]")
        return

    table = Table(title="Conversation History")

    table.add_column("Time", style="cyan")
    table.add_column("Task", style="green")
    table.add_column("Input", style="yellow")

    for item in history:
        table.add_row(
            item["timestamp"],
            item["task"],
            str(item["input"])
        )

    console.print(table)

# =========================
# Validation
# =========================

def validate_input(value, field_name):
    if not value.strip():
        raise ValueError(f"{field_name} cannot be empty!")
    return value

# =========================
# Task Functions
# =========================

def explain_code():
    console.print("\n[bold cyan]Code Explanation[/bold cyan]")

    language = validate_input(
        Prompt.ask("Programming language"),
        "Programming language"
    )

    concept = validate_input(
        Prompt.ask("Concept to explain"),
        "Concept"
    )

    messages = code_template.format_messages(
        language=language,
        concept=concept
    )

    response = llm.invoke(messages)

    console.print(
        Panel(
            response.content,
            title="AI Response",
            border_style="green"
        )
    )

    save_history(
        "Code Explanation",
        {"language": language, "concept": concept},
        response.content
    )

def write_email():
    console.print("\n[bold cyan]Email Writing[/bold cyan]")

    recipient = validate_input(
        Prompt.ask("Recipient"),
        "Recipient"
    )

    purpose = validate_input(
        Prompt.ask("Purpose of email"),
        "Purpose"
    )

    tone = validate_input(
        Prompt.ask("Tone (formal/friendly/professional)"),
        "Tone"
    )

    messages = email_template.format_messages(
        recipient=recipient,
        purpose=purpose,
        tone=tone
    )

    response = llm.invoke(messages)

    console.print(
        Panel(
            response.content,
            title="Generated Email",
            border_style="blue"
        )
    )

    save_history(
        "Email Writing",
        {
            "recipient": recipient,
            "purpose": purpose,
            "tone": tone
        },
        response.content
    )

def answer_question():
    console.print("\n[bold cyan]Question Answering[/bold cyan]")

    question = validate_input(
        Prompt.ask("Enter your question"),
        "Question"
    )

    messages = qa_template.format_messages(
        question=question
    )

    response = llm.invoke(messages)

    console.print(
        Panel(
            response.content,
            title="Answer",
            border_style="magenta"
        )
    )

    save_history(
        "Question Answering",
        {"question": question},
        response.content
    )

def creative_writing():
    console.print("\n[bold cyan]Creative Writing[/bold cyan]")

    topic = validate_input(
        Prompt.ask("Story topic"),
        "Topic"
    )

    style = validate_input(
        Prompt.ask("Style (funny/scary/adventure/sci-fi)"),
        "Style"
    )

    messages = creative_template.format_messages(
        topic=topic,
        style=style
    )

    response = llm.invoke(messages)

    console.print(
        Panel(
            response.content,
            title="Creative Writing",
            border_style="yellow"
        )
    )

    save_history(
        "Creative Writing",
        {"topic": topic, "style": style},
        response.content
    )

# =========================
# Main Menu
# =========================

def show_menu():
    table = Table(title="🤖 Personal AI Assistant")

    table.add_column("Option", style="cyan")
    table.add_column("Task", style="green")

    table.add_row("1", "Code Explanation")
    table.add_row("2", "Email Writing")
    table.add_row("3", "Question Answering")
    table.add_row("4", "Creative Writing")
    table.add_row("5", "View History")
    table.add_row("6", "Exit")

    console.print(table)

def main():
    while True:
        try:
            show_menu()

            choice = Prompt.ask(
                "\nChoose an option",
                choices=["1", "2", "3", "4", "5", "6"]
            )

            if choice == "1":
                explain_code()

            elif choice == "2":
                write_email()

            elif choice == "3":
                answer_question()

            elif choice == "4":
                creative_writing()

            elif choice == "5":
                show_history()

            elif choice == "6":
                console.print(
                    "\n[bold green]Goodbye! 👋[/bold green]"
                )
                break

        except ValueError as e:
            console.print(
                f"[bold red]Error:[/bold red] {e}"
            )

        except Exception as e:
            console.print(
                f"[bold red]Unexpected Error:[/bold red] {e}"
            )

if __name__ == "__main__":
    main()