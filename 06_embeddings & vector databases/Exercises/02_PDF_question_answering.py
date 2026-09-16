from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv

load_dotenv()

# Load PDF
loader = PyPDFLoader("sample.pdf")
documents = loader.load()

# Split
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
chunks = splitter.split_documents(documents)

# Create vector store
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
vectorstore = Chroma.from_documents(chunks, embeddings)

# Setup QA
llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0.3)

prompt = ChatPromptTemplate.from_template("""
Answer based on the context. Include the page number in your answer.

Context:
{context}

Question: {question}

Answer (mention the page number):
""")

def ask_question(question):
    """Ask a question about the PDF"""
    # Retrieve relevant chunks
    results = vectorstore.similarity_search(question, k=3)
    
    # Format context
    context = "\n\n".join([
        f"[Page {doc.metadata.get('page', 'unknown')}]: {doc.page_content}"
        for doc in results
    ])
    
    # Get answer
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})
    
    return answer

# Test
print(ask_question("What is LangChain?"))