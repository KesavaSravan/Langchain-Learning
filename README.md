# LangChain & AI Engineering Learning Path (Multi-Provider: Groq, Gemini, OpenAI, Anthropic)

Welcome to the comprehensive LangChain and AI Agent engineering learning repository! This project is a production-grade, step-by-step curriculum for mastering modern AI application development with seamless multi-provider support:
- ⚡ **Groq** (Default - `openai/gpt-oss-120b`, `llama-3.3-70b-versatile`, `llama-3.1-8b-instant`)
- 🌐 **Google Gemini** (`gemini-2.5-flash`, `gemini-1.5-pro`)
- 🧠 **OpenAI** (`gpt-4o`, `gpt-4o-mini`)
- 🤖 **Anthropic** (`claude-3-5-sonnet-20241022`, `claude-3-5-haiku-20241022`)

Switching between providers is fully decoupled and controlled via your [`.env`](file:///e:/my_learnings/langchain-learning/.env) file with zero code changes needed.

---

## 📁 Repository Curriculum Map

The learning path is organized sequentially from fundamental LLM orchestration to advanced multi-agent systems:

| # | Module | Key Concepts & Topics Covered | Exercises |
| :-: | :--- | :--- | :-: |
| **01** | [**`01_basics/`**](file:///e:/my_learnings/langchain-learning/01_basics) | Model connection, temperature sampling, model comparisons, assistant foundations. | Available |
| **02** | [**`02_prompt & message/`**](file:///e:/my_learnings/langchain-learning/02_prompt%20&%20message) | System/Human/AI message roles, PromptTemplate, ChatPromptTemplate, Few-Shot prompting. | 2 Exercises |
| **03** | [**`03_chains & LCEL/`**](file:///e:/my_learnings/langchain-learning/03_chains%20&%20LCEL) | LangChain Expression Language (LCEL), pipe syntax `|`, Str/Json/List OutputParsers. | 2 Exercises |
| **04** | [**`04_memory & conversation history/`**](file:///e:/my_learnings/langchain-learning/04_memory%20&%20conversation%20history) | ChatMessageHistory, RunnableWithMessageHistory, summary memory, window buffer. | 1 Exercise |
| **05** | [**`05_document_loaders & text_splitters/`**](file:///e:/my_learnings/langchain-learning/05_document_loaders%20&%20text_splitters) | PDF, Web, Text, Directory Loaders; Character, Recursive, Token splitters. | 2 Exercises |
| **06** | [**`06_embeddings & vector databases/`**](file:///e:/my_learnings/langchain-learning/06_embeddings%20&%20vector%20databases) | HuggingFaceEmbeddings (`all-MiniLM-L6-v2`), Chroma & FAISS, similarity scores, MMR. | 2 Exercises |
| **07** | [**`07_RAG (Retrieval-Augmented Generation)/`**](file:///e:/my_learnings/langchain-learning/07_RAG%20%28Retrieval-Augmented%20Generation%29) | Basic RAG, citations & sources, conversational RAG, multi-query & query transformations. | 2 Exercises |
| **08** | [**`08_Agents & Tools/`**](file:///e:/my_learnings/langchain-learning/08_Agents%20&%20Tools) | Autonomous ReAct agents, `@tool` decorator, custom parameters, conversational agent memory. | 2 Exercises |
| **09** | [**`09_advanced_rag & evaluation/`**](file:///e:/my_learnings/langchain-learning/09_advanced_rag%20&%20evaluation) | Contextual compression, cross-encoder reranking, BM25+Dense Hybrid Search, RAG Triad eval. | 1 Exercise |
| **10** | [**`10_structured_output & tool_calling/`**](file:///e:/my_learnings/langchain-learning/10_structured_output%20&%20tool_calling) | `.with_structured_output(Pydantic)`, entity extraction, direct `.bind_tools()`, tool loops. | 1 Exercise |
| **11** | [**`11_langgraph & state_machines/`**](file:///e:/my_learnings/langchain-learning/11_langgraph%20&%20state_machines) | LangGraph StateGraph, conditional edges, ReAct loops, MemorySaver, breakpoints, multi-agent. | 1 Exercise |
| **12** | [**`12_streaming_observability & resilience/`**](file:///e:/my_learnings/langchain-learning/12_streaming_observability%20&%20resilience) | Real-time token streaming, custom telemetry callbacks, LangSmith tracing, fallbacks & retries. | 1 Exercise |
| **13** | [**`13_sql & tabular_data/`**](file:///e:/my_learnings/langchain-learning/13_sql%20&%20tabular_data) | Text-to-SQL generation with SQLite, Safe SQL agent (read-only guardrails), CSV tabular analytics. | 1 Exercise |
| **14** | [**`14_multimodal & vision/`**](file:///e:/my_learnings/langchain-learning/14_multimodal%20&%20vision) | Vision models (`llama-3.2-11b-vision-preview`, `gemini-2.5-flash`), receipt OCR, diagram QA. | 1 Exercise |
| **Projects** | [**`Projects/`**](file:///e:/my_learnings/langchain-learning/Projects) | 5 interactive end-to-end applications (AI Assistant, Writing Assistant, AI Journal, etc.). | Full Apps |

---

## 🚀 Getting Started

### 1. Environment Setup
Create and activate your Python virtual environment:
```bash
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install langchain langchain-groq langchain-google-genai langchain-openai langchain-anthropic langchain-community langchain-huggingface sentence-transformers langgraph faiss-cpu chromadb pydantic python-dotenv rich
```

### 3. API Keys & Multi-Provider Configuration
Create or update your `.env` file in the root directory:
```env
# Choose active provider: 'groq' (default), 'google' / 'gemini', 'openai', 'anthropic'
LLM_PROVIDER=groq

# 1. Groq (Default)
GROQ_API_KEY=gsk_your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-120b

# 2. Google Gemini
GOOGLE_API_KEY=your_gemini_api_key_here
GOOGLE_MODEL=gemini-2.5-flash

# 3. OpenAI
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-4o

# 4. Anthropic
ANTHROPIC_API_KEY=your_anthropic_api_key_here
ANTHROPIC_MODEL=claude-3-5-sonnet-20241022
```

### 4. Using the Multi-Provider Loader in Any Script
```python
from utils.model_loader import get_llm, get_vision_llm

# Automatically uses the provider and model defined in .env
llm = get_llm(temperature=0)
vision_llm = get_vision_llm(temperature=0)
```

---

## ⚡ Multi-Provider Architecture
- **Instant Provider Switching**: Simply toggle `LLM_PROVIDER=google` or `LLM_PROVIDER=openai` or `LLM_PROVIDER=anthropic` in `.env`.
- **Default Groq Performance**: Defaults to Groq (`openai/gpt-oss-120b`) for ultra-low latency and zero setup friction.
- **Enterprise-Ready**: Write your chains, agents, and RAG pipelines once; run them across any major frontier AI model.

Happy Coding & Learning! 🚀
