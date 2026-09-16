from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
from dotenv import load_dotenv

load_dotenv()

print("🚀 Building Document Q&A System...\n")

# Step 1: Load documents
print("📄 Step 1: Loading documents...")
loader = TextLoader("sample.txt")
documents = loader.load()
print(f"   Loaded {len(documents)} documents")

# Step 2: Split into chunks
print("\n✂️  Step 2: Splitting documents...")
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
chunks = splitter.split_documents(documents)
print(f"   Created {len(chunks)} chunks")

# Step 3: Create embeddings
print("\n🧠 Step 3: Creating embeddings...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
print("   Embeddings model loaded")

# Step 4: Create vector database
print("\n💾 Step 4: Creating vector database...")
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings
)
print("   Vector database ready")

# Step 5: Create retriever
print("\n🔍 Step 5: Setting up retriever...")
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}  # Return top 3 chunks
)
print("   Retriever configured")

# Step 6: Create LLM
print("\n🤖 Step 6: Initializing LLM...")
llm = ChatGroq(
    model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
    temperature=0.3  # Lower temp for factual answers
)
print("   LLM ready")

# Step 7: Create prompt
prompt = ChatPromptTemplate.from_template("""
Answer the question based on the context below. If you cannot answer based on the context, say "I don't have enough information to answer that."

Context:
{context}

Question: {question}

Answer:
""")

# Step 8: Create chain
def format_docs(docs):
    """Combine retrieved documents into single string"""
    return "\n\n".join([doc.page_content for doc in docs])

chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

print("\n✅ System ready!\n")
print("="*60)

# Test the system
questions = [
    "What is LangChain?",
    "What are the main features?",
    "How does it help developers?"
]

for question in questions:
    print(f"\n❓ Question: {question}")
    print(f"💬 Answer: {chain.invoke(question)}")
    print("-"*60)