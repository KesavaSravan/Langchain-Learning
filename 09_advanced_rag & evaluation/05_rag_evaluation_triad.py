"""
Module 09: Advanced RAG - Script 05: RAG Evaluation Triad
Demonstrates LLM-as-a-Judge evaluation measuring the 3 pillars of RAG:
1. Context Relevance: Did the retriever fetch relevant context for the query?
2. Groundedness (Faithfulness): Is the answer derived solely from the retrieved context (no hallucinations)?
3. Answer Relevance: Does the generated answer directly address the user query?
"""

from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field
import os
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

load_dotenv()
console = Console()
llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0)

# Schema for evaluation
class RAGEvaluationScore(BaseModel):
    context_relevance_score: int = Field(description="Score 1-5 on whether retrieved context matches the query")
    context_relevance_reason: str = Field(description="Reasoning for context relevance score")
    groundedness_score: int = Field(description="Score 1-5 on whether answer is strictly supported by context (no hallucinations)")
    groundedness_reason: str = Field(description="Reasoning for groundedness score")
    answer_relevance_score: int = Field(description="Score 1-5 on whether answer addresses the user question")
    answer_relevance_reason: str = Field(description="Reasoning for answer relevance score")
    overall_pass: bool = Field(description="True if all scores are >= 4, False otherwise")

eval_parser = JsonOutputParser(pydantic_object=RAGEvaluationScore)

eval_prompt = PromptTemplate(
    template="""
    You are an automated evaluator for RAG (Retrieval-Augmented Generation) systems.
    Evaluate the following RAG output based on the RAG Triad criteria:
    
    1. Context Relevance: Is the retrieved context actually useful for answering the user question?
    2. Groundedness (Faithfulness): Does the answer make claims NOT supported by the retrieved context?
    3. Answer Relevance: Does the answer directly and concisely answer the question asked?
    
    [User Question]:
    {question}
    
    [Retrieved Context]:
    {context}
    
    [Generated Answer]:
    {answer}
    
    {format_instructions}
    """,
    input_variables=["question", "context", "answer"],
    partial_variables={"format_instructions": eval_parser.get_format_instructions()}
)

eval_chain = eval_prompt | llm | eval_parser

# Test Case 1: Excellent RAG execution
test_case_1 = {
    "question": "What is Groq's main chip architecture?",
    "context": "Groq designs Language Processing Units (LPUs) optimized for sequential inference workloads, offering ultra-low latency.",
    "answer": "Groq's main chip architecture is the Language Processing Unit (LPU), designed for ultra-low latency sequential inference."
}

# Test Case 2: Hallucinated / Ungrounded RAG execution
test_case_2 = {
    "question": "When was Python released?",
    "context": "Python was created by Guido van Rossum and is an interpreted high-level programming language.",
    "answer": "Python was created by Guido van Rossum and officially released on February 20, 1991."
}

for i, test in enumerate([test_case_1, test_case_2], 1):
    console.print(f"\n[bold cyan]🧪 Evaluating RAG Execution #{i}[/bold cyan]")
    console.print(f"[yellow]Question:[/yellow] {test['question']}")
    console.print(f"[dim]Context:[/dim] {test['context']}")
    console.print(f"[white]Answer:[/white] {test['answer']}")
    
    eval_result = eval_chain.invoke(test)
    
    table = Table(title=f"Evaluation Report #{i}", show_lines=True)
    table.add_column("Metric", style="cyan")
    table.add_column("Score (1-5)", justify="center", style="green" if eval_result["overall_pass"] else "red")
    table.add_column("Reasoning", style="white")
    
    table.add_row("Context Relevance", f"{eval_result['context_relevance_score']}/5", eval_result["context_relevance_reason"])
    table.add_row("Groundedness", f"{eval_result['groundedness_score']}/5", eval_result["groundedness_reason"])
    table.add_row("Answer Relevance", f"{eval_result['answer_relevance_score']}/5", eval_result["answer_relevance_reason"])
    table.add_row("Overall Verdict", "✅ PASS" if eval_result["overall_pass"] else "❌ FLAG (Ungrounded/Incomplete)", "")
    
    console.print(table)
