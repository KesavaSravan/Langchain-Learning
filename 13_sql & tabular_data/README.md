# Module 13: SQL & Tabular Data Intelligence

Relational databases and CSV sheets store the vast majority of enterprise knowledge. This module covers Text-to-SQL generation, building safe autonomous SQL agents with strict read-only constraints, and natural language analysis over tabular CSV data.

## 📝 Contents

### Text-to-SQL & Database Querying
- **`01_sqlite_text_to_sql.py`**: Creating relational SQLite tables, inspecting database schemas, generating valid SQL queries with `ChatGroq`, and synthesizing conversational answers from result sets.
- **`02_safe_sql_agent.py`**: Autonomous SQL Agent with security guardrails that inspects tables, blocks destructive operations (DROP, DELETE, UPDATE), and self-corrects SQL errors.
- **`03_csv_data_analysis.py`**: Loading, analyzing, and calculating aggregates over structured CSV datasets with LLMs and formatting with Rich tables.

## 🏋️ Exercises

- **`Exercises/01_Company_Sales_Analyst.py`**: Build an executive CFO AI assistant that calculates business metrics like Average Order Value (AOV), revenue breakdown by category, and regional performance.

## 🚀 Key Takeaways
1. **Schema Grounding**: Always provide concise schema descriptions (table names, column names, foreign keys) in the prompt to prevent hallucinated column names.
2. **Enforce Read-Only Safety**: Never give an LLM unconstrained access to a writeable production database without query validation.
3. **Two-Stage Synthesis**: Generate the SQL query first -> Execute against the database -> Synthesize the raw table data into clear insights.
