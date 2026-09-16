from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
import os
from dotenv import load_dotenv
from rich.console import Console

load_dotenv()
console = Console()

# Create knowledge base
documents = [
    Document(page_content="Python is a high-level programming language known for its simplicity and readability."),
    Document(page_content="Python was created by Guido van Rossum and first released in 1991."),
    Document(page_content="Python supports multiple programming paradigms including procedural, object-oriented, and functional programming."),
    Document(page_content="Popular Python frameworks include Django for web development, Flask for microservices, and FastAPI for APIs."),
    Document(page_content="Python is widely used in data science, machine learning, web development, automation, and scientific computing."),
]

# Setup
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma.from_documents(documents, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0.7)

# Conversational RAG prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful assistant answering questions about Python.

Use the context below to answer questions:
{context}

Guidelines:
- Answer based on the context
- Remember previous conversation
- If asked about previous topics, refer to conversation history
- Be conversational and friendly
"""),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}")
])

# Format documents
def format_docs(docs):
    return "\n\n".join([doc.page_content for doc in docs])

# Chat history
chat_history = []

def chat(question):
    """Conversational RAG"""
    
    # Retrieve relevant documents
    docs = retriever.invoke(question)
    context = format_docs(docs)
    
    # Generate response
    chain = prompt | llm | StrOutputParser()
    
    response = chain.invoke({
        "context": context,
        "chat_history": chat_history,
        "question": question
    })
    
    # Update history
    chat_history.append(HumanMessage(content=question))
    chat_history.append(AIMessage(content=response))
    
    return response

# Interactive loop
console.print("\n[bold green]🤖 Conversational RAG Chatbot[/bold green]")
console.print("[yellow]Ask me about Python! Type 'quit' to exit.[/yellow]\n")

while True:
    question = console.input("[bold blue]You:[/bold blue] ")
    
    if question.lower() in ['quit', 'exit', 'bye']:
        console.print("\n[bold red]👋 Goodbye![/bold red]")
        break
    
    if not question.strip():
        continue
    
    answer = chat(question)
    console.print(f"[bold green]AI:[/bold green] {answer}\n")