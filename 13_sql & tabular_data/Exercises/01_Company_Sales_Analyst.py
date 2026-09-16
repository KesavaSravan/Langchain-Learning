"""
Module 13: SQL & Tabular Data - Exercise 01: Enterprise Sales Analyst
Scenario:
Build an interactive multi-table financial analyst agent that:
1. Inspects products, customers, and order history from SQLite.
2. Identifies top-selling product categories, average order values (AOV), and customer churn risk.
3. Formats summary outputs with Rich tables.
"""

from langchain_community.utilities import SQLDatabase
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel

load_dotenv()
console = Console()

console.print(Panel.fit("[bold cyan]💼 Enterprise SQL Business Analyst[/bold cyan]", border_style="cyan"))

db = SQLDatabase.from_uri("sqlite:///ecommerce.db")
llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0)

prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a Chief Financial Officer AI Assistant.
Given the database schema below, generate a clean SQL query to answer the executive request,
then interpret the numbers with strategic business commentary.

Schema:
{schema}
"""),
    ("human", "{question}")
])

sql_gen_prompt = ChatPromptTemplate.from_template("""
Write ONLY an SQLite SQL SELECT query without formatting.
Schema: {schema}
Question: {question}
""")

def analyze_business_metric(question: str):
    console.print(f"\n[bold yellow]Executive Question:[/bold yellow] {question}")
    
    schema = db.get_table_info()
    sql_chain = sql_gen_prompt | llm | StrOutputParser()
    query = sql_chain.invoke({"schema": schema, "question": question}).strip().replace("```sql", "").replace("```", "").strip()
    
    console.print(f"[cyan]Generated SQL:[/cyan] {query}")
    data = db.run(query)
    
    interpreter_prompt = ChatPromptTemplate.from_template("""
Executive Question: {question}
SQL Query: {query}
Raw Data: {data}

Provide an executive briefing answering the question directly and highlighting business implications:
""")
    report = (interpreter_prompt | llm | StrOutputParser()).invoke({
        "question": question,
        "query": query,
        "data": data
    })
    
    console.print(f"[bold green]Executive Briefing:[/bold green]\n{report}\n")

analyze_business_metric("What is our overall Average Order Value (AOV) and how many unique customers placed orders?")
