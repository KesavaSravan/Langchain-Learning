from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser

from dotenv import load_dotenv

from datetime import datetime, timedelta
from collections import Counter

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.prompt import Prompt
from rich.text import Text

import json
import os

# =========================
# LOAD ENV
# =========================

load_dotenv()

# =========================
# RICH CONSOLE
# =========================

console = Console()

# =========================
# LLM SETUP
# =========================

llm = ChatGroq(
    model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
    temperature=0.7
)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
You are a thoughtful AI journal companion.

Your responsibilities:
- Ask reflective questions
- Track moods and emotional patterns
- Track goals and progress
- Provide supportive insights
- Be empathetic and non-judgmental
- Remember previous entries

Keep responses conversational and reflective.
"""
    ),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}")
])

chain = prompt | llm | StrOutputParser()

# =========================
# STORAGE
# =========================

JOURNAL_FILE = "journal_entries.json"

chat_history = []

# =========================
# FILE HANDLING
# =========================

def load_entries():

    if not os.path.exists(JOURNAL_FILE):
        return []

    with open(JOURNAL_FILE, "r") as file:
        return json.load(file)


def save_entries(entries):

    with open(JOURNAL_FILE, "w") as file:
        json.dump(entries, file, indent=4)

# =========================
# MOOD DETECTION
# =========================

def detect_mood(text):

    text = text.lower()

    moods = {
        "😊 Happy": ["happy", "great", "good", "amazing", "excited"],
        "😔 Sad": ["sad", "depressed", "upset", "cry"],
        "😰 Stressed": ["stress", "anxious", "pressure", "overwhelmed"],
        "😡 Angry": ["angry", "frustrated", "mad"],
        "🚀 Motivated": ["motivated", "productive", "focused"]
    }

    for mood, keywords in moods.items():
        for keyword in keywords:
            if keyword in text:
                return mood

    return "😐 Neutral"

# =========================
# SAVE ENTRY
# =========================

def save_entry(user_text, ai_response, mood, goals=None):

    entries = load_entries()

    entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "user_entry": user_text,
        "ai_response": ai_response,
        "mood": mood,
        "goals": goals or []
    }

    entries.append(entry)

    save_entries(entries)

# =========================
# NEW ENTRY
# =========================

def new_entry():

    console.print(
        Panel.fit(
            "[bold cyan]📔 New Journal Entry[/bold cyan]",
            border_style="cyan"
        )
    )

    user_input = Prompt.ask(
        "\n[bold yellow]How was your day?[/bold yellow]"
    )

    mood = detect_mood(user_input)

    response = chain.invoke({
        "chat_history": chat_history,
        "input": user_input
    })

    chat_history.append(HumanMessage(content=user_input))
    chat_history.append(AIMessage(content=response))

    console.print(
        Panel(
            response,
            title="🤖 AI Reflection",
            border_style="green"
        )
    )

    goals = []

    if "goal" in user_input.lower():

        goal = Prompt.ask(
            "\n[bold magenta]Enter goal to track[/bold magenta]"
        )

        goals.append(goal)

    save_entry(user_input, response, mood, goals)

    console.print(
        f"\n[bold green]✅ Entry saved successfully![/bold green]"
    )

    console.print(
        f"[bold blue]Detected Mood:[/bold blue] {mood}"
    )

# =========================
# VIEW ENTRIES
# =========================

def view_entries():

    entries = load_entries()

    if not entries:

        console.print(
            "[bold red]No journal entries found.[/bold red]"
        )
        return

    table = Table(
        title="📚 Journal Entries",
        show_lines=True
    )

    table.add_column("Date", style="cyan")
    table.add_column("Mood", style="magenta")
    table.add_column("Entry", style="white")
    table.add_column("Goals", style="green")

    for entry in entries:

        goals = ", ".join(entry["goals"]) if entry["goals"] else "-"

        table.add_row(
            entry["timestamp"],
            entry["mood"],
            entry["user_entry"][:50] + "...",
            goals
        )

    console.print(table)

# =========================
# MOOD REPORT
# =========================

def mood_report():

    entries = load_entries()

    if not entries:

        console.print(
            "[bold red]No entries available.[/bold red]"
        )
        return

    moods = [entry["mood"] for entry in entries]

    counter = Counter(moods)

    table = Table(title="📊 Mood Analytics")

    table.add_column("Mood", style="cyan")
    table.add_column("Count", style="green")

    for mood, count in counter.items():
        table.add_row(mood, str(count))

    console.print(table)

    most_common = counter.most_common(1)[0]

    console.print(
        Panel.fit(
            f"[bold yellow]Most Frequent Mood:[/bold yellow] {most_common[0]}",
            border_style="yellow"
        )
    )

# =========================
# WEEKLY SUMMARY
# =========================

def weekly_summary():

    entries = load_entries()

    if not entries:

        console.print(
            "[bold red]No entries available.[/bold red]"
        )
        return

    one_week_ago = datetime.now() - timedelta(days=7)

    weekly_entries = []

    for entry in entries:

        timestamp = datetime.strptime(
            entry["timestamp"],
            "%Y-%m-%d %H:%M:%S"
        )

        if timestamp >= one_week_ago:
            weekly_entries.append(entry)

    if not weekly_entries:

        console.print(
            "[bold red]No entries from this week.[/bold red]"
        )
        return

    combined_text = "\n".join(
        [entry["user_entry"] for entry in weekly_entries]
    )

    summary_prompt = f"""
Analyze these journal entries.

Provide:
1. Emotional patterns
2. Positive improvements
3. Recurring concerns
4. Helpful reflections
5. Encouragement

Entries:
{combined_text}
"""

    with console.status(
        "[bold green]Generating weekly reflection...[/bold green]"
    ):

        summary = llm.invoke(summary_prompt)

    console.print(
        Panel(
            summary.content,
            title="🧠 Weekly Reflection",
            border_style="blue"
        )
    )

# =========================
# MAIN MENU
# =========================

def show_menu():

    menu = """
[bold cyan]
1.[/bold cyan] New Entry
[bold cyan]2.[/bold cyan] View Entries
[bold cyan]3.[/bold cyan] Weekly Summary
[bold cyan]4.[/bold cyan] Mood Report
[bold cyan]5.[/bold cyan] Exit
"""

    console.print(
        Panel(
            menu,
            title="📔 AI Journal",
            border_style="cyan"
        )
    )

# =========================
# MAIN LOOP
# =========================

while True:

    show_menu()

    choice = Prompt.ask(
        "[bold yellow]Choose option[/bold yellow]"
    )

    if choice == "1":
        new_entry()

    elif choice == "2":
        view_entries()

    elif choice == "3":
        weekly_summary()

    elif choice == "4":
        mood_report()

    elif choice == "5":

        console.print(
            "\n[bold green]👋 Goodbye! Take care.[/bold green]"
        )

        break

    else:

        console.print(
            "[bold red]Invalid option. Try again.[/bold red]"
        )