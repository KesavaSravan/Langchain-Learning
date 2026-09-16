"""
Module 13: SQL & Tabular Data - Script 03: CSV Tabular Data Analysis
Demonstrates analyzing unstructured and structured CSV datasets using LLMs:
- Inspecting CSV columns and summary statistics
- Running natural language aggregations
- Generating formatted markdown reports
"""

import csv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

load_dotenv()
console = Console()

csv_file = "employee_salaries.csv"

# 1. Create sample CSV
sample_csv_data = """employee_id,department,name,salary_usd,experience_years,rating
EMP_101,Engineering,Aarav Patel,145000,5,4.8
EMP_102,Marketing,Elena Rostova,92000,3,4.2
EMP_103,Engineering,Marcus Vance,180000,8,4.9
EMP_104,Sales,Jessica Alba,115000,4,4.5
EMP_105,Marketing,David Miller,88000,2,3.9
EMP_106,Engineering,Sofia Rodriguez,160000,6,4.7
EMP_107,Sales,Kenji Sato,130000,5,4.6
"""

with open(csv_file, "w", encoding="utf-8") as f:
    f.write(sample_csv_data.strip())

# Read CSV preview
rows = []
with open(csv_file, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        rows.append(row)

# Display Rich table preview
table = Table(title="CSV Data Preview: employee_salaries.csv", show_lines=True)
for col in rows[0].keys():
    table.add_column(col, style="cyan")

for r in rows:
    table.add_row(*[str(v) for v in r.values()])

console.print(table)

# 2. LLM Data Analyst Chain
llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0)

prompt = ChatPromptTemplate.from_template("""
You are a Principal People & Compensation Data Analyst.
Analyze the following CSV dataset carefully and provide precise metrics and insights for the user inquiry.

CSV Dataset:
{csv_data}

Inquiry:
{inquiry}

Analysis & Report:
""")

chain = prompt | llm | StrOutputParser()

inquiries = [
    "What is the average salary in the Engineering department compared to Marketing?",
    "Who is the highest performer based on rating, and what is their compensation?"
]

for q in inquiries:
    console.print(f"\n[bold yellow]🔍 Query:[/bold yellow] [white]{q}[/white]")
    report = chain.invoke({"csv_data": sample_csv_data, "inquiry": q})
    console.print(f"[bold green]📊 Report:[/bold green]\n{report}\n")
    console.print("-" * 60)
