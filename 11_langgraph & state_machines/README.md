# Module 11: LangGraph & State Machines

LangGraph is the industry-standard orchestration framework for building stateful, multi-actor LLM applications and complex cyclic agent workflows. Unlike standard linear chains, LangGraph models agent systems as cyclical graphs with explicit state management, checkpoints, human-in-the-loop approvals, and multi-agent coordination.

## 📝 Contents

### Core Graph Architecture
- **`01_stategraph_basics.py`**: Fundamental mechanics of `StateGraph`, `TypedDict` state schema, node functions, and standard edges connecting `START` to `END`.
- **`02_conditional_routing.py`**: Dynamic branching logic using `add_conditional_edges()` to route execution based on LLM classifier outputs.
- **`03_react_agent_graph.py`**: Constructing a cyclic ReAct agent using `MessagesState`, message reducers (`add_messages`), and the prebuilt `ToolNode` / `tools_condition`.

### Persistence & Production Control
- **`04_memory_and_checkpoints.py`**: Multi-turn session persistence across distinct users using `MemorySaver` and `thread_id` configurations.
- **`05_human_in_the_loop.py`**: Implementing breakpoints (`interrupt_before`) that safely pause execution before high-risk actions, allowing human operators to inspect, edit, or approve state.
- **`06_multi_agent_supervisor.py`**: Hierarchical multi-agent team architecture where a central supervisor delegates subtasks to specialized researcher and coding agents.

## 🏋️ Exercises

- **`Exercises/01_Customer_Support_LangGraph.py`**: Build an automated multi-tier support graph featuring automated FAQ routing, technical diagnostics, and human escalation checkpoints for sensitive billing disputes.

## 🚀 Key Takeaways
1. **Cycles over Linear Chains**: Real-world agents require loops to retry, verify, and correct errors.
2. **State is Immutable & Explicit**: Every node receives the current state and returns updates; message reducers prevent overwriting conversation history.
3. **Deterministic Human Control**: Checkpointing allows you to pause any workflow indefinitely and resume seamlessly.
