"""
Unified Model Loader & Provider Factory
Supports Groq (default), Google Gemini, OpenAI, and Anthropic Claude.
Selection is controlled dynamically via .env settings.
"""

import os
from dotenv import load_dotenv

load_dotenv()

def get_llm(temperature: float = 0, streaming: bool = False, model: str = None, **kwargs):
    """
    Instantiate and return the configured LLM based on LLM_PROVIDER in .env.
    
    Supported LLM_PROVIDER values:
    - 'groq' (default): Uses ChatGroq (GROQ_MODEL or 'openai/gpt-oss-120b')
    - 'google' or 'gemini': Uses ChatGoogleGenerativeAI (GOOGLE_MODEL or 'gemini-2.5-flash')
    - 'openai': Uses ChatOpenAI (OPENAI_MODEL or 'gpt-4o')
    - 'anthropic': Uses ChatAnthropic (ANTHROPIC_MODEL or 'claude-3-5-sonnet-20241022')
    """
    provider = os.getenv("LLM_PROVIDER", "groq").strip().lower()

    if provider == "groq":
        from langchain_groq import ChatGroq
        selected_model = model or os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
        return ChatGroq(model=selected_model, temperature=temperature, streaming=streaming, **kwargs)

    elif provider in ["google", "gemini"]:
        from langchain_google_genai import ChatGoogleGenerativeAI
        selected_model = model or os.getenv("GOOGLE_MODEL", os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
        return ChatGoogleGenerativeAI(model=selected_model, temperature=temperature, streaming=streaming, **kwargs)

    elif provider == "openai":
        from langchain_openai import ChatOpenAI
        selected_model = model or os.getenv("OPENAI_MODEL", "gpt-4o")
        return ChatOpenAI(model=selected_model, temperature=temperature, streaming=streaming, **kwargs)

    elif provider in ["anthropic", "claude"]:
        from langchain_anthropic import ChatAnthropic
        selected_model = model or os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022")
        return ChatAnthropic(model=selected_model, temperature=temperature, streaming=streaming, **kwargs)

    else:
        # Fallback to Groq
        from langchain_groq import ChatGroq
        selected_model = model or os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
        return ChatGroq(model=selected_model, temperature=temperature, streaming=streaming, **kwargs)


def get_vision_llm(temperature: float = 0, model: str = None, **kwargs):
    """
    Instantiate and return the configured Vision-capable LLM based on LLM_PROVIDER in .env.
    """
    provider = os.getenv("LLM_PROVIDER", "groq").strip().lower()

    if provider == "groq":
        from langchain_groq import ChatGroq
        selected_model = model or os.getenv("GROQ_VISION_MODEL", "llama-3.2-11b-vision-preview")
        return ChatGroq(model=selected_model, temperature=temperature, **kwargs)

    elif provider in ["google", "gemini"]:
        from langchain_google_genai import ChatGoogleGenerativeAI
        selected_model = model or os.getenv("GOOGLE_VISION_MODEL", "gemini-2.5-flash")
        return ChatGoogleGenerativeAI(model=selected_model, temperature=temperature, **kwargs)

    elif provider == "openai":
        from langchain_openai import ChatOpenAI
        selected_model = model or os.getenv("OPENAI_VISION_MODEL", "gpt-4o")
        return ChatOpenAI(model=selected_model, temperature=temperature, **kwargs)

    elif provider in ["anthropic", "claude"]:
        from langchain_anthropic import ChatAnthropic
        selected_model = model or os.getenv("ANTHROPIC_VISION_MODEL", "claude-3-5-sonnet-20241022")
        return ChatAnthropic(model=selected_model, temperature=temperature, **kwargs)

    else:
        from langchain_groq import ChatGroq
        selected_model = model or os.getenv("GROQ_VISION_MODEL", "llama-3.2-11b-vision-preview")
        return ChatGroq(model=selected_model, temperature=temperature, **kwargs)


def get_active_provider_summary() -> dict:
    """Return dictionary with active provider and model info."""
    provider = os.getenv("LLM_PROVIDER", "groq").strip().lower()
    return {
        "provider": provider,
        "default_model": {
            "groq": os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
            "google": os.getenv("GOOGLE_MODEL", "gemini-2.5-flash"),
            "openai": os.getenv("OPENAI_MODEL", "gpt-4o"),
            "anthropic": os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022")
        }.get(provider, "openai/gpt-oss-120b")
    }
