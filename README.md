# LangChain Learning with Groq

Welcome to my LangChain learning repository! This project is a collection of scripts and exercises focused on learning LangChain, specifically using the blazing-fast Groq API and the `llama-3.3-70b-versatile` model.

## 📁 Repository Structure

The learning path is organized into sequential modules:

- **`01_basics/`**: Getting started with LangChain and connecting to the Groq API.
- **`02_prompt & message/`**: Deep dive into Prompt Engineering, including Message objects, Prompt Templates, and Few-Shot Prompting.
- **`03_chains & LCEL/`**: Learning how to chain components together using the LangChain Expression Language (LCEL) and output parsers.
- **`04_memory & conversation history/`**: Implementing chat memory to allow LLMs to remember past interactions and context in a conversation.
- **`05_document_loaders & text_splitters/`**: Ingesting documents from various sources and splitting text into manageable chunks for processing.
- **`06_embeddings & vector databases/`**: Generating numerical representations of text and storing/retrieving them efficiently for semantic search.
- **`07_RAG (Retrieval-Augmented Generation)/`**: Building Retrieval-Augmented Generation systems to query and converse with external data sources.
- **`Projects/`**: End-to-end projects demonstrating real-world applications of LangChain concepts.

## 🚀 Getting Started

1. **Clone the repository**
2. **Install dependencies**: Make sure you have `langchain`, `langchain-groq`, and `python-dotenv` installed.
   ```bash
   pip install langchain langchain-groq python-dotenv
   ```
3. **Environment Setup**: Create a `.env` file in the root directory and add your Groq API key:
   ```env
   GROQ_API_KEY=your_api_key_here
   ```

## 🧠 What is LangChain?
LangChain is a framework for developing applications powered by language models. It provides standard interfaces for chains, agents, memory, and more, allowing you to build complex LLM applications easily.

## ⚡ Why Groq?
Groq provides ultra-fast inference for open-source models like Llama 3. It allows for rapid prototyping and incredibly responsive applications.

Happy Learning!
