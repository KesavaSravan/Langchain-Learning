# Module 10: Structured Output & Tool Calling

Modern production LLM applications require deterministic, type-safe outputs and the ability to trigger exact function calls. This module covers native `.with_structured_output()` using Pydantic, entity extraction, and function/tool calling mechanics.

## 📝 Contents

### Structured Data Extraction
- **`01_pydantic_structured_output.py`**: Using `llm.with_structured_output(PydanticModel)` to enforce schema compliance with type validation, default values, and field descriptions.
- **`02_entity_extraction.py`**: Extracting complex nested entities (executives, corporate deals, dates, amounts) from messy articles and unformatted text.

### Tool & Function Calling Mechanics
- **`03_tool_calling_mechanics.py`**: Deep dive into how tool binding works under the hood: binding tools with `llm.bind_tools()`, parsing `AIMessage.tool_calls`, executing the function, and returning `ToolMessage` payloads.
- **`04_dynamic_tool_routing.py`**: Building an autonomous multi-step reasoning loop that dynamically executes tools until the LLM decides no more tool calls are needed.

## 🏋️ Exercises

- **`Exercises/01_Resume_Parser.py`**: Build an automated HR resume intelligence parser that transforms unformatted CVs into validated candidate profiles.

## 🚀 Key Takeaways
1. **Pydantic Validation**: `with_structured_output()` uses JSON schema constraints natively supported by Groq's high-speed inference engine.
2. **ToolMessage Schema**: Always pair every `tool_call_id` in `AIMessage.tool_calls` with a matching `ToolMessage(content=..., tool_call_id=...)`.
3. **Descriptions are Prompts**: The docstring and field descriptions you write in Pydantic / `@tool` directly guide the LLM's decisions.
