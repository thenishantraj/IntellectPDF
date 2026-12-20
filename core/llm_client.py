"""
Gemini LLM Client with automatic model fallback (gemini-3.5-flash-lite primary).
"""

import os
import re
from typing import Any, Optional

import streamlit as st
from google import genai

GEMINI_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
)


def resolve_api_key() -> str:
    """Resolve Gemini API key strictly from Streamlit Secrets or environment variables."""
    for env_key in ("GOOGLE_API_KEY", "GEMINI_API_KEY"):
        try:
            if hasattr(st, "secrets") and env_key in st.secrets:
                val = str(st.secrets[env_key]).strip()
                if val:
                    return val
        except Exception:
            pass
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    return ""


def get_gemini_client(api_key: str) -> Optional[Any]:
    if not api_key:
        return None
    try:
        return genai.Client(api_key=api_key)
    except Exception:
        return None


def generate_content(client: Any, contents: Any, config: Any = None) -> Any:
    """Invoke Gemini across prioritized models with automatic fallback on 404/retired errors."""
    if client is None:
        raise RuntimeError("Gemini client is not initialized. Check your API key in Secrets.")

    last_exc: Optional[Exception] = None
    for model_name in GEMINI_MODELS:
        try:
            return client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )
        except Exception as exc:
            last_exc = exc
            continue
    raise last_exc if last_exc else RuntimeError("All Gemini models failed.")


def clean_json_response(raw_response: str) -> str:
    """Strip markdown code fences from JSON responses."""
    raw = (raw_response or "").strip()
    match = re.search(r"```(?:json)?\s*(.*?)\s*```", raw, re.DOTALL)
    if match:
        return match.group(1).strip()
    return raw
