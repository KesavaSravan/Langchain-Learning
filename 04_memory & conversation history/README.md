# Module 4: Memory & Conversation History

This module explores how to give Large Language Models (LLMs) "memory." Out of the box, LLMs are stateless—they don't remember previous interactions. To build chatbots and conversational agents, we need to pass the conversation history along with every new prompt.

## 🎯 Learning Objectives

By the end of this module, you should understand:
1. **Statelessness of LLMs**: Why memory is required for conversational context.
2. **Manual History Management**: How to append previous messages to the prompt manually.
3. **LangChain Memory Components**: Using built-in memory utilities to handle history automatically.
4. **Different Memory Strategies**: Understanding when to use Buffer Memory, Window Memory, or Summary Memory to manage context window limits.

## 🛠️ Key Concepts

### 1. Manual History Management
The most fundamental approach is manually storing `HumanMessage` and `AIMessage` objects in a list and passing the entire list to the LLM upon each new request.

### 2. ConversationBufferMemory
A straightforward memory implementation that stores the complete sequence of messages and directly injects them into the prompt.

### 3. ConversationBufferWindowMemory
Stores only the last `k` interactions. This is crucial for long conversations to prevent exceeding the model's token limit and to reduce API costs.

### 4. ConversationSummaryMemory
Instead of storing raw messages, this memory strategy uses an LLM to generate a running summary of the conversation over time. This keeps the context size small while preserving the core information.

## 📝 Files in this Module
- `01_manual_history.py`: Managing state by manually appending messages to a list.
- `02_buffer_memory.py`: Using basic buffer memory to store all interactions.
- `03_message_history_modern.py`: Implementing modern LangChain abstractions for message history.
- `04_interactive_chatbot.py`: A complete, run-in-terminal conversational chatbot.
- `05_window_memory.py`: Limiting history size with windowed memory.
- `06_summary_memory.py`: Using LLM-generated summaries to compress long conversation histories.
- `Exercise/`: Practical challenges to solidify memory concepts.
