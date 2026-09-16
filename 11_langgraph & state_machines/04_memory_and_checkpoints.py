"""
Module 11: LangGraph & State Machines - Script 04: Memory & Checkpoints
Demonstrates session state persistence across multi-turn user conversations
using LangGraph Checkpointers (MemorySaver) and thread_id configurations.
"""

from typing import Annotated, Sequence
from typing_extensions import TypedDict
from langchain_groq import ChatGroq
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
import os
from dotenv import load_dotenv
from rich.console import Console

load_dotenv()
console = Console()

class State(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0.7)

def chatbot(state: State) -> dict:
    return {"messages": [llm.invoke(state["messages"])]}

# Build graph with MemorySaver Checkpointer
builder = StateGraph(State)
builder.add_node("chatbot", chatbot)
builder.add_edge(START, "chatbot")

# Attach in-memory checkpointer
checkpointer = MemorySaver()
graph = builder.compile(checkpointer=checkpointer)

# Simulate two separate users with distinct thread_ids
config_alice = {"configurable": {"thread_id": "session_user_alice"}}
config_bob = {"configurable": {"thread_id": "session_user_bob"}}

console.print("[bold cyan]=== User Alice's Conversation (Thread 1) ===[/bold cyan]")
# Turn 1 Alice
r1 = graph.invoke({"messages": [HumanMessage(content="Hello! My favorite color is Emerald Green and I live in Seattle.")]}, config=config_alice)
console.print(f"[green]Alice:[/green] Hello! My favorite color is Emerald Green and I live in Seattle.")
console.print(f"[bold]AI:[/bold] {r1['messages'][-1].content}\n")

console.print("[bold cyan]=== User Bob's Conversation (Thread 2) ===[/bold cyan]")
# Turn 1 Bob
r2 = graph.invoke({"messages": [HumanMessage(content="Hi! I am Bob and I love playing chess in Tokyo.")]}, config=config_bob)
console.print(f"[green]Bob:[/green] Hi! I am Bob and I love playing chess in Tokyo.")
console.print(f"[bold]AI:[/bold] {r2['messages'][-1].content}\n")

console.print("[bold cyan]=== Follow-up Testing Memory Isolation ===[/bold cyan]")
# Turn 2 Alice - testing if memory recalled Alice's context, not Bob's
r3 = graph.invoke({"messages": [HumanMessage(content="What is my favorite color and where do I live?")]}, config=config_alice)
console.print(f"[green]Alice asks:[/green] What is my favorite color and where do I live?")
console.print(f"[bold]AI (Alice Thread):[/bold] {r3['messages'][-1].content}\n")

# Turn 2 Bob
r4 = graph.invoke({"messages": [HumanMessage(content="What hobby did I mention?")]}, config=config_bob)
console.print(f"[green]Bob asks:[/green] What hobby did I mention?")
console.print(f"[bold]AI (Bob Thread):[/bold] {r4['messages'][-1].content}")
