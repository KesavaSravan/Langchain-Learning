"""
Module 10: Structured Output & Tool Calling - Exercise 01: Intelligent Resume & Candidate Parser
Scenario:
Build an automated HR parsing system that takes raw resume text and parses it into strongly-typed
Pydantic data models for candidate profiling, skill categorization, and seniority grading.
"""

from langchain_groq import ChatGroq
from pydantic import BaseModel, Field
from typing import List, Optional
import os
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

load_dotenv()
console = Console()

class ExperienceItem(BaseModel):
    role_title: str = Field(description="Job title")
    company: str = Field(description="Company name")
    years_or_dates: str = Field(description="Duration or years worked")
    achievements: List[str] = Field(description="Key contributions and achievements")

class CandidateProfile(BaseModel):
    full_name: str = Field(description="Candidate's full name")
    email: Optional[str] = Field(description="Email address")
    estimated_experience_years: float = Field(description="Total estimated years of relevant industry experience")
    seniority_level: str = Field(description="'Junior', 'Mid', 'Senior', 'Staff', or 'Principal'")
    technical_skills: List[str] = Field(description="Programming languages, frameworks, vector DBs, cloud tools")
    work_history: List[ExperienceItem] = Field(description="Chronological work history")
    suitability_score_out_of_100: int = Field(description="Fit score for a Senior AI / LangChain Engineer role")
    hiring_manager_notes: str = Field(description="Brief summary of candidate strengths and fit")

raw_resume = """
ALEXANDER RIVERA
Email: alex.rivera.dev@gmail.com | Location: Austin, TX | LinkedIn: linkedin.com/in/arivera-ai

SUMMARY
Senior AI Software Engineer with 6+ years of experience developing distributed backend services and 
production-grade LLM applications. Specialized in LangChain, LangGraph, vector search optimization, 
and high-throughput inference caching with Groq and FastAPI.

WORK EXPERIENCE
Lead AI Engineer | SynthAI Systems (2023 - Present)
- Architected enterprise multi-agent RAG pipelines processing over 2M support tickets/month.
- Reduced retrieval latency by 45% using hybrid BM25 + dense FAISS embedding reranking.
- Mentored a team of 5 junior and mid-level machine learning engineers.

Backend & Data Engineer | CloudWave Analytics (2020 - 2023)
- Built streaming data pipelines using Kafka, Python, and PostgreSQL.
- Implemented automated schema validation and ETL data quality monitoring.

SKILLS
Languages: Python, SQL, Rust (Basic)
AI / ML: LangChain, LangGraph, Groq, ChromaDB, HuggingFace, PyTorch, Ollama
Infrastructure: Docker, Kubernetes, AWS (S3, ECS, Lambda), CI/CD GitHub Actions
"""

console.print(Panel.fit("[bold cyan]📄 AI Resume & Candidate Profile Parser[/bold cyan]", border_style="cyan"))

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0)
parser_llm = llm.with_structured_output(CandidateProfile)

candidate: CandidateProfile = parser_llm.invoke(raw_resume)

console.print(f"[bold green]Candidate:[/bold green] {candidate.full_name} ({candidate.email})")
console.print(f"[bold cyan]Seniority Level:[/bold cyan] {candidate.seniority_level} (~{candidate.estimated_experience_years} years)")
console.print(f"[bold yellow]Suitability Score (AI Engineer Role):[/bold yellow] {candidate.suitability_score_out_of_100}/100")
console.print(f"[bold magenta]Technical Skills:[/bold magenta] {', '.join(candidate.technical_skills)}")

table = Table(title="\nWork Experience Breakdown", show_lines=True)
table.add_column("Company", style="cyan")
table.add_column("Role", style="yellow")
table.add_column("Duration", style="green")
table.add_column("Key Achievements", style="white")

for exp in candidate.work_history:
    table.add_row(exp.company, exp.role_title, exp.years_or_dates, "\n".join([f"• {a}" for a in exp.achievements]))

console.print(table)
console.print(f"\n[bold]Hiring Manager Summary:[/bold]\n{candidate.hiring_manager_notes}")
