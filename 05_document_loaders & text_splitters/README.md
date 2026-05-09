# Module 5: Document Loaders & Text Splitters

This module covers the essential first steps of the Retrieval-Augmented Generation (RAG) pipeline: ingesting documents from various sources and splitting them into manageable chunks. This process is crucial because Large Language Models (LLMs) have context window limits, and feeding them entire documents is often impossible or inefficient.

## 📝 Contents

### 1. Document Loaders
Document loaders pull data from different sources and convert them into LangChain `Document` objects. A `Document` contains two main properties: `page_content` (the actual text) and `metadata` (information about the source).

- **`01_text_loader.py`**: Demonstrates the simplest loader, `TextLoader`, which reads standard `.txt` files. It shows how the text is loaded into the `page_content` and the file path is stored in `metadata`.
- **`02_pdf_loader.py`**: Uses `PyPDFLoader` to extract text from PDF documents. It loads the PDF page by page, creating a separate `Document` object for each page, keeping track of page numbers in the metadata.
- **`03_web_loader.py`**: Shows how to use `WebBaseLoader` to scrape and load content directly from web pages (URLs). This is highly useful for QA based on live website data.
- **`04_directory_loader.py`**: Uses `DirectoryLoader` to bulk load all files of a specific type (e.g., all `.txt` files) from a given directory. It handles multiple files at once and applies a specific loader to each.

### 2. Text Splitters
Once documents are loaded, they need to be broken down into smaller chunks to fit into the LLM's context window and to retrieve only the most relevant parts during a search.

- **`05_character_splitter.py`**: Demonstrates the `CharacterTextSplitter`, which splits text based on a specific character count. You define a `separator` (like a double newline `\n\n`), `chunk_size`, and `chunk_overlap` (to maintain context between adjacent chunks).
- **`06_recursive_splitter.py`**: Introduces the **recommended** `RecursiveCharacterTextSplitter`. Instead of splitting strictly by character count, it tries to split recursively using a list of separators (e.g., `["\n\n", "\n", " ", ""]`). This is much better at preserving the semantic structure of the text, keeping paragraphs and sentences intact.
- **`07_split_documents.py`**: Shows how to apply text splitters directly to LangChain `Document` objects using `split_documents()`. Crucially, this method automatically copies and preserves the original `metadata` for every resulting text chunk.
- **`08_token_splitter.py`**: Uses `TokenTextSplitter` to split text based on actual token count rather than character count. This is vital because LLM context limits are strictly based on tokens, ensuring your chunks will always fit the model's constraints perfectly.

### 3. Application & Utilities
- **`09_document_qa_prep.py`**: A practical, combined example showing how to prepare a mix of documents (PDFs and Text files) for a real-world Question & Answering (Q&A) system. It dynamically selects the appropriate loader based on the file extension and then applies a recursive splitter to all loaded documents.
- **`create_sample_pdf.py`**: A handy utility script using the `reportlab` library to generate a sample PDF file (`sample.pdf`) locally for testing the PDF loaders.

## 🚀 Getting Started

1. **Install Extra Dependencies**: Some loaders require additional packages. For PDFs, you'll need `pypdf`, and to create the sample PDF, you need `reportlab`.
   ```bash
   pip install pypdf reportlab
   ```

2. **Generate Sample Data**: Run the utility script to create `sample.pdf` if it doesn't already exist.
   ```bash
   python create_sample_pdf.py
   ```

3. **Run the Examples**: Navigate through the scripts sequentially to see how each component works:
   ```bash
   python 01_text_loader.py
   ```
