from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rich.console import Console

console = Console()

# Load documents
loader = DirectoryLoader("data/", glob="**/*.txt", loader_cls=TextLoader)
documents = loader.load()

console.print(f"[green]📄 Loaded {len(documents)} documents[/green]")

# Split
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(documents)

console.print(f"[green]✂️  Created {len(chunks)} chunks[/green]")

# Create embeddings and vector store
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./knowledge_base"
)

console.print("[green]✅ Knowledge base ready![/green]\n")

# Interactive search
while True:
    query = console.input("[bold blue]Search (or 'quit'):[/bold blue] ")
    
    if query.lower() in ['quit', 'exit']:
        break
    
    results = vectorstore.similarity_search(query, k=3)
    
    console.print(f"\n[yellow]🔍 Found {len(results)} results:[/yellow]\n")
    
    for i, doc in enumerate(results, 1):
        console.print(f"[cyan]{i}. Source:[/cyan] {doc.metadata['source']}")
        console.print(f"   {doc.page_content[:200]}...\n")