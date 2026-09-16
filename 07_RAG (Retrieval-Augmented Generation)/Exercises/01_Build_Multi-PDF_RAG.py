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

def create_multi_pdf_rag(pdf_files):
    """Create RAG from multiple PDFs"""
    
    # Load all PDFs
    all_chunks = []
    for pdf_file in pdf_files:
        loader = PyPDFLoader(pdf_file)
        docs = loader.load()
        
        # Split
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=100
        )
        chunks = splitter.split_documents(docs)
        all_chunks.extend(chunks)
    
    print(f"📚 Loaded {len(all_chunks)} chunks from {len(pdf_files)} PDFs")
    
    # Create vector store
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vectorstore = Chroma.from_documents(all_chunks, embeddings)
    
    # Setup RAG
    llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0.3)
    
    prompt = ChatPromptTemplate.from_template("""
Answer based on context. Cite the source PDF and page number.

Context:
{context}

Question: {question}

Answer (include source and page):
""")
    
    def format_docs(docs):
        return "\n\n".join([
            f"[{doc.metadata['source']}, Page {doc.metadata.get('page', 'N/A')}]\n{doc.page_content}"
            for doc in docs
        ])
    
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": lambda x: x
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return rag_chain

# Usage
chain = create_multi_pdf_rag(["sample.pdf", "another.pdf"])  # Add more PDFs
answer = chain.invoke("What is LangChain?")
print(answer)