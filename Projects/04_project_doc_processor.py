from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    WebBaseLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import track
from rich import print
import json
import os


console = Console()


class DocumentProcessor:
    def __init__(self, chunk_size=1000, chunk_overlap=100):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

        self.all_chunks = []
        self.processed_files = []

    # -----------------------------
    # Loader Selection
    # -----------------------------
    def get_loader(self, source):
        """Return appropriate loader based on file type"""

        if source.startswith("http://") or source.startswith("https://"):
            return WebBaseLoader(source)

        elif source.endswith(".pdf"):
            return PyPDFLoader(source)

        elif source.endswith(".txt"):
            return TextLoader(source)

        else:
            raise ValueError(f"Unsupported file type: {source}")

    # -----------------------------
    # Process Single File
    # -----------------------------
    def process_file(self, source):
        """Load, split, and store document chunks"""

        console.rule(f"[bold blue]Processing[/bold blue] {source}")

        try:
            loader = self.get_loader(source)

            # Load documents
            documents = loader.load()

            # Split documents
            chunks = self.splitter.split_documents(documents)

            # Detect file type
            if source.startswith("http"):
                file_type = "url"
            else:
                file_type = source.split(".")[-1]

            # Add metadata
            for index, chunk in enumerate(chunks):
                chunk.metadata["chunk_index"] = index + 1
                chunk.metadata["total_chunks"] = len(chunks)
                chunk.metadata["file_type"] = file_type

            self.all_chunks.extend(chunks)
            self.processed_files.append(source)

            console.print(
                f"[green]✓ Created {len(chunks)} chunks from {source}[/green]"
            )

        except Exception as e:
            console.print(f"[red]Error processing {source}: {e}[/red]")

    # -----------------------------
    # Process Multiple Files
    # -----------------------------
    def process_files(self, sources):
        """Process multiple files"""

        for source in track(
            sources,
            description="[cyan]Processing files..."
        ):
            self.process_file(source)

    # -----------------------------
    # Generate Report
    # -----------------------------
    def generate_report(self):
        """Display processing statistics"""

        console.rule("[bold green]Processing Report[/bold green]")

        total_chunks = len(self.all_chunks)

        if total_chunks == 0:
            console.print("[red]No chunks available[/red]")
            return

        total_chars = sum(
            len(chunk.page_content)
            for chunk in self.all_chunks
        )

        avg_chunk_size = total_chars / total_chunks

        # Main Summary Table
        summary_table = Table(title="Summary Statistics")

        summary_table.add_column("Metric", style="cyan")
        summary_table.add_column("Value", style="green")

        summary_table.add_row(
            "Total Files Processed",
            str(len(self.processed_files))
        )

        summary_table.add_row(
            "Total Chunks Created",
            str(total_chunks)
        )

        summary_table.add_row(
            "Average Chunk Size",
            f"{avg_chunk_size:.0f} characters"
        )

        console.print(summary_table)

        # File Breakdown Table
        breakdown_table = Table(title="File Breakdown")

        breakdown_table.add_column("Source", style="yellow")
        breakdown_table.add_column("Chunks", style="magenta")

        file_stats = {}

        for chunk in self.all_chunks:
            source = chunk.metadata.get("source", "unknown")
            file_stats[source] = file_stats.get(source, 0) + 1

        for source, count in file_stats.items():
            breakdown_table.add_row(source, str(count))

        console.print(breakdown_table)

    # -----------------------------
    # Export Chunks
    # -----------------------------
    def export_chunks(self, output_file="chunks.json"):
        """Export chunks + metadata to JSON"""

        data = []

        for chunk in self.all_chunks:
            data.append({
                "content": chunk.page_content,
                "metadata": chunk.metadata
            })

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        console.print(
            f"[bold green]✓ Exported chunks to {output_file}[/bold green]"
        )

    # -----------------------------
    # Search Functionality
    # -----------------------------
    def search(self, keyword, limit=3):
        """Search chunks containing keyword"""

        matches = []

        for chunk in self.all_chunks:
            if keyword.lower() in chunk.page_content.lower():
                matches.append(chunk)

        console.rule(f"[bold magenta]Search Results: {keyword}[/bold magenta]")

        console.print(
            f"[green]Found {len(matches)} matching chunks[/green]\n"
        )

        if not matches:
            return

        for i, chunk in enumerate(matches[:limit], start=1):

            preview = chunk.page_content[:300]

            panel = Panel(
                preview,
                title=f"Match {i}",
                subtitle=f"Source: {chunk.metadata.get('source')}",
                expand=False
            )

            console.print(panel)


# =====================================================
# Example Usage
# =====================================================

if __name__ == "__main__":

    files_to_process = [
        "sample.txt",
        "sample.pdf",
        "https://python.langchain.com/docs/introduction/"
    ]

    processor = DocumentProcessor(
        chunk_size=1000,
        chunk_overlap=100
    )

    # Process Files
    processor.process_files(files_to_process)

    # Generate Report
    processor.generate_report()

    # Export Chunks
    processor.export_chunks("chunks.json")

    # Search
    processor.search("langchain")