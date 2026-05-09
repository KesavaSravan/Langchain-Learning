from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def process_url(url, keyword):
    """Load URL, split, and find keyword"""
    
    # Load webpage
    print(f"🌐 Loading {url}...")
    loader = WebBaseLoader(url)
    documents = loader.load()
    
    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(documents)
    print(f"✂️  Split into {len(chunks)} chunks")
    
    # Find matching chunks
    matches = [
        chunk for chunk in chunks 
        if keyword.lower() in chunk.page_content.lower()
    ]
    
    print(f"\n🔍 Found {len(matches)} chunks with '{keyword}':\n")
    
    for i, chunk in enumerate(matches, 1):
        print(f"--- Match {i} ---")
        print(chunk.page_content[:300] + "...")
        print()

# Test
process_url(
    "https://python.langchain.com/docs/get_started/introduction",
    "langchain"
)