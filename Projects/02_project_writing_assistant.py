from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.prompt import Prompt
from rich import box
from datetime import datetime

load_dotenv()

console = Console()

# LLM
llm = ChatGroq(
    model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
    temperature=0.7
)

# =========================
# OUTPUT PARSER
# =========================
parser = StrOutputParser()

# =========================
# CHAINS
# =========================

# Improve Writing
improve_chain = (
    ChatPromptTemplate.from_template(
        """
        Improve the clarity, readability, and quality of this text:

        {text}
        """
    )
    | llm
    | parser
)

# Grammar Check
grammar_chain = (
    ChatPromptTemplate.from_template(
        """
        Fix grammar, punctuation, and spelling mistakes in this text:

        {text}
        """
    )
    | llm
    | parser
)

# Formal Tone
formal_chain = (
    ChatPromptTemplate.from_template(
        """
        Convert this text into a professional formal tone:

        {text}
        """
    )
    | llm
    | parser
)

# Casual Tone
casual_chain = (
    ChatPromptTemplate.from_template(
        """
        Convert this text into a friendly casual tone:

        {text}
        """
    )
    | llm
    | parser
)

# Summarize
summary_chain = (
    ChatPromptTemplate.from_template(
        """
        Summarize the following text in a concise way:

        {text}
        """
    )
    | llm
    | parser
)

# Expand
expand_chain = (
    ChatPromptTemplate.from_template(
        """
        Expand the following text with more details and explanations:

        {text}
        """
    )
    | llm
    | parser
)

# =========================
# SAVE RESULT TO FILE
# =========================
def save_to_file(task, original, result):
    filename = "writing_results.txt"

    with open(filename, "a", encoding="utf-8") as file:
        file.write("\n" + "=" * 60 + "\n")
        file.write(f"Task: {task}\n")
        file.write(f"Time: {datetime.now()}\n\n")

        file.write("ORIGINAL:\n")
        file.write(original + "\n\n")

        file.write("RESULT:\n")
        file.write(result + "\n")
        file.write("=" * 60 + "\n")

    console.print(
        f"\n[green]✓ Result saved to {filename}[/green]"
    )

# =========================
# DISPLAY BEFORE / AFTER
# =========================
def show_comparison(original, result):

    table = Table(
        title="Before vs After",
        box=box.ROUNDED,
        show_lines=True
    )

    table.add_column("Original", style="red", width=50)
    table.add_column("Improved", style="green", width=50)

    table.add_row(original, result)

    console.print(table)

# =========================
# PROCESS TASK
# =========================
def process_task(task_name, chain, text):

    console.print(
        Panel.fit(
            f"[cyan]Processing {task_name}...[/cyan]"
        )
    )

    result = chain.invoke({"text": text})

    show_comparison(text, result)

    save_to_file(task_name, text, result)

# =========================
# MENU
# =========================
def show_menu():

    console.print(
        Panel.fit(
            "[bold magenta]✍️ AI Writing Assistant[/bold magenta]",
            border_style="blue"
        )
    )

    console.print("[yellow]1.[/yellow] Improve Writing")
    console.print("[yellow]2.[/yellow] Check Grammar")
    console.print("[yellow]3.[/yellow] Change Tone")
    console.print("[yellow]4.[/yellow] Summarize")
    console.print("[yellow]5.[/yellow] Expand")
    console.print("[yellow]6.[/yellow] Exit")


# =========================
# MAIN
# =========================
def main():

    while True:

        show_menu()

        choice = Prompt.ask(
            "\n[bold cyan]Choose an option[/bold cyan]"
        )

        # EXIT
        if choice == "6":
            console.print(
                "\n[bold green]Goodbye! 👋[/bold green]"
            )
            break

        # TEXT INPUT
        text = Prompt.ask(
            "\n[bold white]Enter your text[/bold white]"
        )

        # IMPROVE WRITING
        if choice == "1":
            process_task(
                "Improve Writing",
                improve_chain,
                text
            )

        # CHECK GRAMMAR
        elif choice == "2":
            process_task(
                "Grammar Check",
                grammar_chain,
                text
            )

        # CHANGE TONE
        elif choice == "3":

            console.print("\n1. Formal")
            console.print("2. Casual")

            tone_choice = Prompt.ask(
                "\nChoose tone"
            )

            if tone_choice == "1":
                process_task(
                    "Formal Tone",
                    formal_chain,
                    text
                )

            elif tone_choice == "2":
                process_task(
                    "Casual Tone",
                    casual_chain,
                    text
                )

            else:
                console.print(
                    "[red]Invalid tone choice[/red]"
                )

        # SUMMARIZE
        elif choice == "4":
            process_task(
                "Summarize",
                summary_chain,
                text
            )

        # EXPAND
        elif choice == "5":
            process_task(
                "Expand",
                expand_chain,
                text
            )

        else:
            console.print(
                "[red]Invalid choice. Try again.[/red]"
            )


if __name__ == "__main__":
    main()