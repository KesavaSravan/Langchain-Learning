from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from dotenv import load_dotenv

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.markdown import Markdown

from datetime import datetime

import os
import json

load_dotenv()

console = Console()


class DocumentAssistant:

    def __init__(self, db_path="./doc_assistant_db"):

        self.db_path = db_path

        # Embedding model
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        # LLM
        self.llm = ChatGroq(
            model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
            temperature=0.3
        )

        # Q&A history
        self.qa_history = []

        # Load existing DB if available
        db_file = os.path.join(db_path, "chroma.sqlite3")

        if os.path.exists(db_file):

            self.vectorstore = Chroma(
                persist_directory=db_path,
                embedding_function=self.embeddings
            )

            console.print(
                "[green]✅ Loaded existing vector database[/green]"
            )

        else:
            self.vectorstore = None

            console.print(
                "[yellow]⚠️ No database found. Add documents first.[/yellow]"
            )

    # ==========================================================
    # LOAD DOCUMENTS
    # ==========================================================

    def load_document(self, file_path):

        if file_path.endswith(".pdf"):
            loader = PyPDFLoader(file_path)

        elif file_path.endswith(".txt"):
            loader = TextLoader(file_path, encoding="utf-8")

        else:
            console.print(
                f"[red]❌ Unsupported file type: {file_path}[/red]"
            )
            return []

        return loader.load()

    # ==========================================================
    # ADD DOCUMENTS
    # ==========================================================

    def add_documents(self, file_paths):

        all_chunks = []

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=100
        )

        for file_path in file_paths:

            if not os.path.exists(file_path):
                console.print(
                    f"[red]❌ File not found: {file_path}[/red]"
                )
                continue

            console.print(
                f"[cyan]📄 Processing:[/cyan] {file_path}"
            )

            try:
                docs = self.load_document(file_path)

                # Split documents
                chunks = splitter.split_documents(docs)

                # Add metadata
                for i, chunk in enumerate(chunks):

                    chunk.metadata["chunk_id"] = i
                    chunk.metadata["file_name"] = os.path.basename(
                        file_path
                    )

                all_chunks.extend(chunks)

                console.print(
                    f"[green]✅ Created {len(chunks)} chunks[/green]"
                )

            except Exception as e:
                console.print(
                    f"[red]❌ Error processing {file_path}: {e}[/red]"
                )

        if not all_chunks:
            console.print("[red]No chunks to add[/red]")
            return

        # Create or update vector DB
        if self.vectorstore is None:

            self.vectorstore = Chroma.from_documents(
                documents=all_chunks,
                embedding=self.embeddings,
                persist_directory=self.db_path
            )

        else:
            self.vectorstore.add_documents(all_chunks)

        console.print(
            f"[bold green]✅ Added total {len(all_chunks)} chunks[/bold green]"
        )

    # ==========================================================
    # ASK QUESTION
    # ==========================================================

    def ask(self, question):

        if self.vectorstore is None:
            return "No documents loaded. Add documents first."

        console.print(
            "\n[cyan]🔍 Searching relevant documents...[/cyan]"
        )

        # Better retrieval with diversity
        results = self.vectorstore.max_marginal_relevance_search(
            question,
            k=4,
            fetch_k=10
        )

        if not results:
            return "No relevant documents found."

        # Build context
        context_parts = []

        sources = []

        for doc in results:

            source = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page", "N/A")

            sources.append({
                "source": source,
                "page": page
            })

            context_parts.append(
                f"""
Source: {os.path.basename(source)}
Page: {page}

Content:
{doc.page_content}
"""
            )

        context = "\n\n".join(context_parts)

        # Prompt
        prompt = ChatPromptTemplate.from_template(
            """
You are a helpful document assistant.

Answer ONLY using the provided context.

If the answer is not in the context, say:
"I could not find that information in the documents."

Always cite sources and page numbers.

Context:
{context}

Question:
{question}

Answer:
"""
        )

        chain = prompt | self.llm | StrOutputParser()

        console.print(
            "[cyan]🤖 Generating answer...[/cyan]"
        )

        answer = chain.invoke({
            "context": context,
            "question": question
        })

        # Save history
        history_item = {
            "timestamp": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            "question": question,
            "answer": answer,
            "sources": sources
        }

        self.qa_history.append(history_item)

        # Display sources
        self.display_sources(results)

        return answer

    # ==========================================================
    # DISPLAY SOURCES
    # ==========================================================

    def display_sources(self, docs):

        table = Table(title="Retrieved Sources")

        table.add_column("File", style="cyan")
        table.add_column("Page", style="yellow")
        table.add_column("Chunk", style="green")

        for doc in docs:

            table.add_row(
                doc.metadata.get("file_name", "unknown"),
                str(doc.metadata.get("page", "N/A")),
                str(doc.metadata.get("chunk_id", "N/A"))
            )

        console.print(table)

    # ==========================================================
    # SHOW HISTORY
    # ==========================================================

    def show_history(self):

        if not self.qa_history:
            console.print("[yellow]No history available[/yellow]")
            return

        table = Table(title="Q&A History")

        table.add_column("No", style="cyan")
        table.add_column("Time", style="magenta")
        table.add_column("Question", style="yellow")
        table.add_column("Answer", style="green")

        for i, qa in enumerate(self.qa_history, 1):

            short_answer = qa["answer"][:80]

            if len(qa["answer"]) > 80:
                short_answer += "..."

            table.add_row(
                str(i),
                qa["timestamp"],
                qa["question"],
                short_answer
            )

        console.print(table)

    # ==========================================================
    # EXPORT HISTORY
    # ==========================================================

    def export_history(self):

        if not self.qa_history:
            console.print(
                "[yellow]No history available to export[/yellow]"
            )
            return

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )

        filename = f"qa_history_{timestamp}.md"

        with open(filename, "w", encoding="utf-8") as f:

            f.write("# Document Assistant Q&A History\n\n")

            for i, qa in enumerate(self.qa_history, 1):

                f.write(f"## Question {i}\n\n")

                f.write(f"**Time:** {qa['timestamp']}\n\n")

                f.write(f"### Question\n")
                f.write(f"{qa['question']}\n\n")

                f.write(f"### Answer\n")
                f.write(f"{qa['answer']}\n\n")

                f.write(f"### Sources\n")

                for source in qa["sources"]:

                    f.write(
                        f"- {source['source']} "
                        f"(Page: {source['page']})\n"
                    )

                f.write("\n---\n\n")

        console.print(
            f"[bold green]✅ Exported history to {filename}[/bold green]"
        )

    # ==========================================================
    # SAVE HISTORY JSON
    # ==========================================================

    def save_history_json(self):

        filename = "qa_history.json"

        with open(filename, "w", encoding="utf-8") as f:
            json.dump(
                self.qa_history,
                f,
                indent=4
            )

        console.print(
            f"[green]✅ Saved JSON history to {filename}[/green]"
        )


# ==========================================================
# MAIN INTERFACE
# ==========================================================

def main():

    assistant = DocumentAssistant()

    console.print(
        Panel.fit(
            "[bold green]📚 Personal Document Assistant[/bold green]",
            border_style="green"
        )
    )

    console.print(
        "[yellow]Commands:[/yellow]"
    )

    console.print(
        """
[cyan]
add      -> Add documents
ask      -> Ask question
history  -> Show Q&A history
export   -> Export Q&A history
save     -> Save history as JSON
quit     -> Exit
[/cyan]
"""
    )

    while True:

        try:

            cmd = console.input(
                "\n[bold blue]Command:[/bold blue] "
            ).strip().lower()

            # ==========================================
            # QUIT
            # ==========================================

            if cmd == "quit":

                console.print(
                    "[green]👋 Goodbye![/green]"
                )
                break

            # ==========================================
            # ADD
            # ==========================================

            elif cmd == "add":

                files = console.input(
                    "Enter file paths (comma-separated): "
                )

                file_list = [
                    f.strip()
                    for f in files.split(",")
                ]

                assistant.add_documents(file_list)

            # ==========================================
            # ASK
            # ==========================================

            elif cmd == "ask":

                question = console.input(
                    "\n[bold yellow]Question:[/bold yellow] "
                )

                answer = assistant.ask(question)

                console.print(
                    Panel(
                        Markdown(answer),
                        title="Answer",
                        border_style="green"
                    )
                )

            # ==========================================
            # HISTORY
            # ==========================================

            elif cmd == "history":

                assistant.show_history()

            # ==========================================
            # EXPORT
            # ==========================================

            elif cmd == "export":

                assistant.export_history()

            # ==========================================
            # SAVE JSON
            # ==========================================

            elif cmd == "save":

                assistant.save_history_json()

            # ==========================================
            # UNKNOWN
            # ==========================================

            else:

                console.print(
                    "[red]❌ Unknown command[/red]"
                )

        except KeyboardInterrupt:

            console.print(
                "\n[yellow]Interrupted by user[/yellow]"
            )
            break

        except Exception as e:

            console.print(
                f"[red]❌ Error: {e}[/red]"
            )


if __name__ == "__main__":
    main()