# Module 12: Streaming, Observability & Resilience

Deploying LLM applications to production requires high perceived responsiveness, deep observability into prompt execution traces, and resilience against API rate limits and unexpected downtime. This module covers streaming, telemetry callbacks, LangSmith instrumentation, and failover patterns.

## 📝 Contents

### Streaming & User Experience
- **`01_terminal_token_streaming.py`**: Real-time token streaming with `chain.stream()` to eliminate user-perceived waiting times.

### Telemetry & Instrumentation
- **`02_custom_callbacks.py`**: Creating custom `BaseCallbackHandler` classes to measure inference latency, token counts, and execution throughput.
- **`03_langsmith_tracing.py`**: Configuring LangSmith tracing with metadata, tags, and run names for debugging multi-step chains and agent runs.

### Production Reliability
- **`04_fallbacks_and_retries.py`**: Implementing automated failover strategies with `.with_fallbacks()` and retry policies with `.with_retry()`.

## 🏋️ Exercises

- **`Exercises/01_Production_Guardrails.py`**: Build a resilient AI gateway combining real-time streaming, latency telemetry, and automatic model fallback.

## 🚀 Key Takeaways
1. **Streaming is Imperative for UX**: Even fast models benefit from instant first-token streaming.
2. **Observe Everything**: Tracing inputs, outputs, and token counts is crucial for troubleshooting hallucinations and managing inference costs.
3. **Design for Failure**: Always configure fallbacks to fast, lightweight models (like `llama-3.1-8b-instant`) in case primary models experience transient outages.
