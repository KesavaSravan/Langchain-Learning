"""
Module 10: Structured Output & Tool Calling - Script 01: Pydantic Structured Output
Demonstrates using .with_structured_output(PydanticModel) with ChatGroq.
Guarantees validated, strongly-typed Python objects from LLM generation.
"""

from langchain_groq import ChatGroq
from pydantic import BaseModel, Field
from typing import List, Optional
import os
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel

load_dotenv()
console = Console()

# 1. Define Pydantic Models for structured output
class MovieReviewAnalysis(BaseModel):
    movie_title: str = Field(description="The title of the movie being reviewed")
    genre: List[str] = Field(description="Primary genres associated with the movie")
    sentiment: str = Field(description="Overall sentiment: 'positive', 'negative', or 'mixed'")
    rating_out_of_10: float = Field(description="Inferred or stated rating out of 10")
    key_pros: List[str] = Field(description="Key strengths mentioned by the reviewer")
    key_cons: List[str] = Field(description="Key weaknesses or criticisms mentioned")
    recommendation: bool = Field(description="Whether the reviewer recommends watching it")
    summary: str = Field(description="A concise 2-sentence summary of the review")

console.print(Panel.fit("[bold cyan]01: Strongly-Typed Pydantic Structured Output[/bold cyan]", border_style="cyan"))

# 2. Initialize Groq model with structured output
llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0)
structured_llm = llm.with_structured_output(MovieReviewAnalysis)

# 3. Unstructured Review Text
review_text = """
Denis Villeneuve's Dune: Part Two is an absolute cinematic triumph. The visuals and sound design are out of this world,
especially the breathtaking sandworm riding sequence and Austin Butler's chilling performance as Feyd-Rautha.
Timothée Chalamet gives a commanding performance. However, at 2 hours and 46 minutes, the pacing in the middle hour drags
slightly, and some book purists might disagree with the changes made to Chani's character arc.
Still, it's easily a 9.2/10 and an essential theater experience for all sci-fi fans!
"""

console.print("[bold yellow]📝 Input Unstructured Review:[/bold yellow]")
console.print(f"[dim]{review_text.strip()}[/dim]\n")

# 4. Invoke model
analysis: MovieReviewAnalysis = structured_llm.invoke(review_text)

# 5. Display structured result
console.print("[bold green]✅ Extracted Pydantic Object:[/bold green]\n")
console.print(f"[bold cyan]Movie Title:[/bold cyan] {analysis.movie_title}")
console.print(f"[bold cyan]Genres:[/bold cyan] {', '.join(analysis.genre)}")
console.print(f"[bold cyan]Sentiment:[/bold cyan] {analysis.sentiment.upper()}")
console.print(f"[bold cyan]Rating:[/bold cyan] {analysis.rating_out_of_10}/10")
console.print(f"[bold cyan]Recommended?:[/bold cyan] {'Yes 👍' if analysis.recommendation else 'No 👎'}")
console.print(f"[bold cyan]Pros:[/bold cyan] {analysis.key_pros}")
console.print(f"[bold cyan]Cons:[/bold cyan] {analysis.key_cons}")
console.print(f"[bold cyan]Summary:[/bold cyan] {analysis.summary}")
console.print(f"\n[bold magenta]Raw Python Type:[/bold magenta] {type(analysis)}")
