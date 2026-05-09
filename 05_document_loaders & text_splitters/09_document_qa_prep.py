from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os

def prepare_documents_for_qa(file_paths, chunk_size=1000):
    """
    Prepare documents for Q&A system
    
    This is what companies do for:
    - Customer support bots
    - Internal knowledge bases
    - Legal document analysis
    """
    
    all_chunks = []
    
    for file_path in file_paths:
        print(f"📄 Processing {file_path}...")
        
        # Choose loader based on file type
        if file_path.endswith('.pdf'):
            loader = PyPDFLoader(file_path)
        elif file_path.endswith('.txt'):
            loader = TextLoader(file_path)
        else:
            print(f"⚠️  Unsupported file type: {file_path}")
            continue
        
        # Load
        documents = loader.load()
        
        # Split
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=100,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        
        chunks = splitter.split_documents(documents)
        all_chunks.extend(chunks)
        
        print(f"  ✓ Created {len(chunks)} chunks")
    
    print(f"\n✅ Total: {len(all_chunks)} chunks ready for Q&A")
    return all_chunks

# Example usage
file_paths = ["sample.txt", "sample.pdf"]
chunks = prepare_documents_for_qa(file_paths)

# Preview
print("\n=== Sample Chunk ===")
print(f"Content: {chunks[0].page_content[:200]}...")
print(f"Metadata: {chunks[0].metadata}")