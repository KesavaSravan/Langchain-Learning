# Module 3: Chains & LCEL

This module dives into LangChain Expression Language (LCEL) and how to chain different components together to build complex workflows.

## 🎯 Learning Objectives

By the end of this module, you should understand:
1. **LCEL Syntax**: Using the pipe `|` operator to compose chains.
2. **Output Parsers**: Transforming raw LLM outputs (AIMessage objects) into usable formats like Strings, Lists, or JSON.
3. **Multi-Step Chains**: Connecting the output of one chain as the input to another.

## 🛠️ Key Concepts

### LangChain Expression Language (LCEL)
LCEL provides a declarative way to easily compose chains together. It simplifies building, streaming, and debugging.

```python
chain = prompt | llm | output_parser
```
In this flow:
1. The `prompt` template formats the input variables into a message list.
2. The `llm` receives the messages and generates an `AIMessage`.
3. The `output_parser` extracts the raw string content from the `AIMessage`.

### Output Parsers
By default, `ChatGroq` returns an `AIMessage` object. Output parsers, like `StrOutputParser`, help clean this up:
```python
from langchain_core.output_parsers import StrOutputParser
# Extracts just the text content from the LLM's response
```

## 📝 Files in this Module
- `01_simple_chain.py`: Basic LCEL chain construction.
- `02_multi_step_chain.py`: Connecting multiple chains sequentially.
- `03_combined_chain.py`: Advanced chain combinations.
- `04_json_parser.py`: Forcing and parsing JSON output.
- `05_list_parser.py`: Extracting comma-separated lists.
- `06_translator_chain.py`: A practical language translation chain.
