# Module 1: LangChain Basics

This module covers the absolute fundamentals of using LangChain with the Groq API.

## 🎯 Learning Objectives

By the end of this module, you should understand:
1. **Setting up the Environment**: How to securely load API keys using `python-dotenv`.
2. **Initializing the LLM**: How to create a `ChatGroq` instance and connect to models like `openai/gpt-oss-120b` (configurable via `.env`).
3. **Basic Invocation**: How to send a simple string prompt to the LLM and receive a response.
4. **Model Comparison & Parameters**: Exploring different models and parameters like `temperature` to control the randomness of the output.

## 🛠️ Key Concepts

### Connecting to Groq
To use Groq with LangChain, we use the `ChatGroq` class:
```python
import os
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(
    model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
    temperature=0.7
)
```

### Making a Request
The simplest way to get a response is using the `invoke()` method:
```python
response = llm.invoke("What is LangChain?")
print(response.content)
```

## 📝 Files in this Module
- `01_first_app.py`: The "Hello World" of LangChain.
- `02_groq_temperature_test.py`: Experimenting with model temperature.
- `03_groq_model_comparison.py`: Comparing different models.
- `04_groq_assistant.py`: A simple interactive assistant.
