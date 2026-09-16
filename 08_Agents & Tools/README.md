# Module 8: Agents & Tools

This module introduces autonomous AI Agents that can reason, plan, and take actions in the real world using Tools. Unlike simple chains, Agents use LLMs as reasoning engines to decide which actions to take, execute them, observe results, and repeat until the objective is reached.

## 📝 Contents

### Core Agent Concepts
- **`01_simple_tool.py`**: Defining your first basic tool with the `Tool` class and running a mathematical reasoning ReAct agent.
- **`02_custom_tools.py`**: Creating custom tools with input validation and multiple parameters.
- **`03_research_agent.py`**: Building a research assistant agent equipped with search and text processing tools.
- **`04_tool_decorator.py`**: The modern `@tool` decorator syntax for clean, Pythonic tool creation with docstring schema parsing.
- **`05_agent_with_memory.py`**: Equipping agents with conversational memory so they can retain context across multi-turn user interactions.

## 🏋️ Exercises

The `Exercises/` folder contains real-world practice challenges:
- **`01_File_Assistant_Agent.py`**: Build an autonomous file-system assistant agent that can read, inspect, and summarize files.
- **`02_Customer_Service_Agent.py`**: Build a full customer service agent with order lookup, refund policies, and escalations.

## 🚀 Key Takeaways
1. **ReAct Paradigm**: Thought -> Action -> Observation -> Final Answer.
2. **Tools as Interfaces**: Clear docstrings and type hints are vital because LLMs rely on descriptions to know *when* and *how* to invoke each tool.
3. **Groq Speed**: High-speed inference enables agents to complete multi-step reasoning loops in milliseconds.
