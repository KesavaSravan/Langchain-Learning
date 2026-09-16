"""
Module 13: SQL & Tabular Data - Script 01: Text-to-SQL Chain
Demonstrates:
1. Creating a sample SQLite database with Customers, Products, and Orders.
2. Generating syntactically valid SQLite queries from natural language questions.
3. Executing the SQL query and formatting the final answer with ChatGroq.
"""

import sqlite3
from langchain_community.utilities import SQLDatabase
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

load_dotenv()
console = Console()

# 1. Create in-memory/local SQLite database for demo
db_path = "ecommerce.db"
conn = sqlite3.connect(db_path)
cursor = conn.cursor()

# Create tables
cursor.execute("""
CREATE TABLE IF NOT EXISTS customers (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    email TEXT UNIQUE,
    country TEXT
);
""")

cursor.execute("""
CREATE TABLE IF NOT EXISTS products (
    id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    category TEXT,
    price REAL
);
""")

cursor.execute("""
CREATE TABLE IF NOT EXISTS orders (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER,
    product_id INTEGER,
    quantity INTEGER,
    order_date TEXT,
    FOREIGN KEY(customer_id) REFERENCES customers(id),
    FOREIGN KEY(product_id) REFERENCES products(id)
);
""")

# Seed data
cursor.execute("DELETE FROM orders;")
cursor.execute("DELETE FROM products;")
cursor.execute("DELETE FROM customers;")

cursor.executemany("INSERT INTO customers VALUES (?, ?, ?, ?)", [
    (1, "Alice Smith", "alice@example.com", "USA"),
    (2, "Bob Jones", "bob@example.com", "UK"),
    (3, "Carlos Ray", "carlos@example.com", "Spain"),
    (4, "Diana Prince", "diana@example.com", "USA")
])

cursor.executemany("INSERT INTO products VALUES (?, ?, ?, ?)", [
    (101, "Wireless Noise-Canceling Headphones", "Electronics", 199.99),
    (102, "Ergonomic Mechanical Keyboard", "Electronics", 129.50),
    (103, "Organic Roast Coffee Beans 1kg", "Groceries", 24.99),
    (104, "Stainless Steel Water Bottle", "Home & Kitchen", 18.00)
])

cursor.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?)", [
    (1001, 1, 101, 1, "2026-01-15"),
    (1002, 1, 103, 3, "2026-02-10"),
    (1003, 2, 102, 2, "2026-02-14"),
    (1004, 3, 104, 5, "2026-03-01"),
    (1005, 4, 101, 2, "2026-03-05")
])

conn.commit()
conn.close()

# 2. Connect via LangChain SQLDatabase
db = SQLDatabase.from_uri(f"sqlite:///{db_path}")
llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0)

# 3. SQL Query Generation Prompt
sql_prompt = ChatPromptTemplate.from_template("""
You are an expert SQLite developer. Given the database schema below, write ONLY a syntactically correct SQLite query.
Do NOT include markdown formatting like ```sql or explanations. Return ONLY the raw SQL query.

Database Schema:
{schema}

User Question: {question}
SQL Query:
""")

# 4. Answer Generation Prompt
answer_prompt = ChatPromptTemplate.from_template("""
Based on the database schema, user question, SQL query, and SQL execution results, provide a clear, natural language answer.

Schema:
{schema}

User Question: {question}
SQL Query: {query}
SQL Result: {result}

Final Answer:
""")

def run_text_to_sql(question: str):
    console.print(f"\n[bold yellow]❓ Question:[/bold yellow] [white]{question}[/white]")
    
    schema = db.get_table_info()
    
    # Generate SQL
    gen_chain = sql_prompt | llm | StrOutputParser()
    raw_query = gen_chain.invoke({"schema": schema, "question": question}).strip().replace("```sql", "").replace("```", "").strip()
    
    console.print(f"[cyan]⚡ Generated SQL:[/cyan] [bold green]{raw_query}[/bold green]")
    
    # Execute query
    try:
        query_result = db.run(raw_query)
        console.print(f"[dim]Raw DB Output: {query_result}[/dim]")
    except Exception as e:
        console.print(f"[red]Execution error: {e}[/red]")
        return
        
    # Synthesize answer
    ans_chain = answer_prompt | llm | StrOutputParser()
    final_answer = ans_chain.invoke({
        "schema": schema,
        "question": question,
        "query": raw_query,
        "result": query_result
    })
    
    console.print(f"[bold green]💬 Answer:[/bold green] {final_answer}")

run_text_to_sql("Which customer has spent the most money in total across all their orders?")
run_text_to_sql("How many units of Electronics items were sold in total?")
