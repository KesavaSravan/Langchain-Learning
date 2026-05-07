# Module 2: Prompts & Messaging

This module explores how to structure and manage interactions with LLMs using LangChain's prompting tools.

## 🎯 Learning Objectives

By the end of this module, you should understand:
1. **Message Types**: Differentiating between `SystemMessage`, `HumanMessage`, and `AIMessage`.
2. **Prompt Templates**: Creating reusable, dynamic prompts using `PromptTemplate`.
3. **Chat Prompt Templates**: Structuring multi-role prompt templates for conversational models.
4. **Few-Shot Prompting**: Guiding the LLM's output format by providing examples within the prompt.

## 🛠️ Key Concepts

### Message Objects
LangChain uses specific objects to represent the roles in a conversation:
- `SystemMessage`: Sets the behavior, context, and rules for the AI.
- `HumanMessage`: The user's input or question.
- `AIMessage`: The model's response.

### Prompt Templates
Instead of hardcoding strings, `ChatPromptTemplate` allows you to define a structure with placeholders:
```python
from langchain_core.prompts import ChatPromptTemplate

template = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that speaks like a pirate."),
    ("human", "{question}")
])

prompt = template.invoke({"question": "How do I bake a cake?"})
```

## 📝 Files in this Module
- `01_messages_basics.py`: Using fundamental message objects.
- `02_conversation_history.py`: Managing conversational context.
- `03_prompt_template.py`: Basic prompt templates.
- `04_template_reuse.py`: Reusing template structures.
- `05_chat_prompt_template.py`: Multi-role chat templates.
- `06_multiturn_template.py`: Templates for multi-turn conversations.
- `07_few_shot_prompting.py`: Teaching the model via examples.
