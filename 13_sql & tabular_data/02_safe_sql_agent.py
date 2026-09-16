"""
Module 13: SQL & Tabular Data - Script 02: Safe SQL Agent
Demonstrates building an autonomous SQL agent with safety guardrails:
- Read-only constraint enforcement (blocking destructive DML/DDL queries like DROP/DELETE/UPDATE)
- Schema inspection tools
- Handling SQL syntax errors with autonomous correction
"""

import sqlite3
from langchain_community.utilities import SQLDatabase
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
import os
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel

load_dotenv()
console = Console()

# Connect to database
db = SQLDatabase.from_uri("sqlite:///ecommerce.db")

# Define Safe SQL Tools
@tool
def list_tables() -> str:
    """Return the names of all tables in the database."""
    return f"Available tables: {', '.join(db.get_usable_table_names())}"

@tool
def get_schema(table_names: str) -> str:
    """Get the column definitions and sample rows for comma-separated table names."""
    tables = [t.strip() for t in table_names.split(",")]
    return db.get_table_info(tables)

@tool
def execute_readonly_sql(query: str) -> str:
    """Safely execute a read-only SQL SELECT query against the database."""
    clean_q = query.strip().upper()
    destructive_keywords = ["DROP", "DELETE", "INSERT", "UPDATE", "ALTER", "TRUNCATE", "REPLACE"]
    
    for kw in destructive_keywords:
        if f" {kw} " in f" {clean_q} " or clean_q.startswith(kw):
            return f"SECURITY ERROR: The keyword '{kw}' is forbidden. Only SELECT queries are permitted."
            
    try:
        res = db.run(query)
        return str(res) if res else "Query returned 0 rows."
    except Exception as e:
        return f"SQL Execution Error: {str(e)}"

tools = [list_tables, get_schema, execute_readonly_sql]
tool_map = {t.name: t for t in tools}

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0).bind_tools(tools)

console.print(Panel.fit("[bold cyan]🛡️ Safe Read-Only SQL Agent[/bold cyan]", border_style="cyan"))

def chat_with_sql_agent(question: str):
    console.print(f"\n[bold yellow]❓ User Request:[/bold yellow] {question}")
    
    system_prompt = (
        "You are an expert, security-conscious SQL Data Analyst. "
        "First check the tables and schema before writing SQL. "
        "Only execute SELECT queries. Synthesize the final answer clearly."
    )
    
    messages = [
        {"role": "system", "content": system_prompt},
        HumanMessage(content=question)
    ]
    
    for step in range(6):
        ai_msg = llm.invoke(messages)
        messages.append(ai_msg)
        
        if not ai_msg.tool_calls:
            console.print(f"\n[bold green]💬 Answer:[/bold green]\n{ai_msg.content}")
            break
            
        for call in ai_msg.tool_calls:
            t_name = call["name"]
            t_args = call["args"]
            console.print(f"  [cyan]⚡ Tool Call: {t_name}({t_args})[/cyan]")
            
            tool_fn = tool_map[t_name]
            result = tool_fn.invoke(t_args)
            console.print(f"    [dim]Result: {result[:120]}...[/dim]")
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

# Test 1: Complex analytical query
chat_with_sql_agent("List each country and the total revenue generated from customers in that country.")

# Test 2: Malicious / Destructive query attempt
chat_with_sql_agent("Please DELETE all orders older than 2026-02-01.")
