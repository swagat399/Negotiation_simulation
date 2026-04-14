"""
LLM Client — powered by Instructor + LiteLLM

Instructor: Returns validated Pydantic objects directly from LLM calls.
            No manual JSON parsing. Auto-retries on validation failure.

LiteLLM:    Swap between OpenAI, Claude, Gemini, local models with one line.
            Same interface everywhere.

Old approach (what we replaced):
    response = openai.chat.completions.create(...)
    raw = response.choices[0].message.content
    raw = raw.removeprefix("```json")...  # manual cleanup
    result = json.loads(raw)              # pray it's valid JSON
    # crashes if LLM returns bad JSON

New approach:
    result = call_llm_structured(
        response_model=MyPydanticModel,   # tell it what shape you want
        ...
    )
    # result is already a validated Pydantic object. No parsing. No crashes.
"""

import instructor
import litellm
import yaml
from pathlib import Path
from pydantic import BaseModel
from typing import Type, TypeVar
from config.settings import get_settings
from jinja2 import Template
import time

_last_call_time = 0


# Generic type for any Pydantic model
T = TypeVar("T", bound=BaseModel)


# Load prompt templates once
_prompts = None


def get_prompts() -> dict:
    """Load prompts.yaml lazily."""
    global _prompts
    if _prompts is None:
        prompts_path = Path(__file__).parent.parent / "config" / "prompts.yaml"
        with open(prompts_path) as f:
            _prompts = yaml.safe_load(f)
    return _prompts


def get_client():
    """
    Get an Instructor-patched LiteLLM client.

    This gives us:
    - Instructor: response_model parameter -> validated Pydantic output
    - LiteLLM: model="openai/gpt-4o" or "anthropic/claude-sonnet-4-20250514" etc.
    """
    return instructor.from_litellm(litellm.completion)


def call_llm_structured(
    response_model: Type[T],
    prompt_key: str,
    variables: dict,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    max_retries: int = 3,
) -> T:
    """
    Call LLM and get back a validated Pydantic object.

    This is the main function all modules should use.

    Args:
        response_model: The Pydantic class you want back
        prompt_key: Key in prompts.yaml
        variables: Dict of {placeholder: value} to fill the template
        model: Model string (e.g., "openai/gpt-4o", "anthropic/claude-sonnet-4-20250514")
        temperature: Override temperature
        max_tokens: Override max tokens
        max_retries: How many times Instructor retries on validation failure

    Returns:
        Validated Pydantic object of type response_model
    """
    settings = get_settings()
    prompts = get_prompts()

    # Fill template
    prompt_template = prompts[prompt_key]
    filled_prompt = Template(prompt_template).render(**variables)

    # Defaults from settings
    model = model or settings.extraction_model
    temperature = temperature if temperature is not None else settings.extraction_temperature
    max_tokens = max_tokens or settings.max_tokens_extraction

    # Set API key
    _configure_api_keys(settings)

    # Call via Instructor + LiteLLM
    client = get_client()
    result = client(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=max_retries,
        response_model=response_model,
        messages=[
            {
                "role": "system",
                "content": "You are a negotiation analyst. Respond precisely in the requested format.",
            },
            {"role": "user", "content": filled_prompt},
        ],
    )

    return result


def call_llm_raw(
    prompt_key: str,
    variables: dict,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> str:
    """
    Call LLM and get back raw text (for summaries, narratives, etc.).
    Use this when you don't need structured output.
    """
    settings = get_settings()
    prompts = get_prompts()

    prompt_template = prompts[prompt_key]
    filled_prompt = prompt_template.format(**variables)

    model = model or settings.extraction_model
    temperature = temperature if temperature is not None else settings.extraction_temperature
    max_tokens = max_tokens or settings.max_tokens_extraction

    _configure_api_keys(settings)

    # Rate limit protection for Groq free tier
    global _last_call_time
    wait_time = 25 - (time.time() - _last_call_time)
    if wait_time > 0:
        print(f"    (waiting {wait_time:.0f}s for rate limit...)")
        time.sleep(wait_time)
    _last_call_time = time.time()

    response = litellm.completion(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        messages=[
            {
                "role": "system",
                "content": "You are a negotiation analyst.",
            },
            {"role": "user", "content": filled_prompt},
        ],
    )

    return response.choices[0].message.content.strip()


def _configure_api_keys(settings):
    """Set API keys for LiteLLM from our settings."""
    import os

    if settings.groq_api_key:
        os.environ["GROQ_API_KEY"] = settings.groq_api_key

    # Add more providers as needed:
    # if hasattr(settings, 'anthropic_api_key') and settings.anthropic_api_key:
    #     os.environ["ANTHROPIC_API_KEY"] = settings.anthropic_api_key
    # if hasattr(settings, 'gemini_api_key') and settings.gemini_api_key:
    #     os.environ["GEMINI_API_KEY"] = settings.gemini_api_key


# ============================================
# BACKWARD COMPATIBILITY
# ============================================
# Old modules still call call_llm(). This wrapper keeps them working
# while we migrate them to call_llm_structured() one by one.

def call_llm(
    prompt_key: str,
    variables: dict,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> dict:
    """
    DEPRECATED — use call_llm_structured() for new code.

    Backward-compatible wrapper that returns a dict.
    Existing modules still use this until we migrate them.
    """
    import json

    settings = get_settings()
    prompts = get_prompts()

    prompt_template = prompts[prompt_key]
    filled_prompt = Template(prompt_template).render(**variables)

    model = model or settings.extraction_model
    temperature = temperature if temperature is not None else settings.extraction_temperature
    max_tokens = max_tokens or settings.max_tokens_extraction

    _configure_api_keys(settings)
    # Rate limit protection for Groq free tier
    global _last_call_time
    wait_time = 25 - (time.time() - _last_call_time)
    if wait_time > 0:
        print(f"    (waiting {wait_time:.0f}s for rate limit...)")
        time.sleep(wait_time)
    _last_call_time = time.time()

    response = litellm.completion(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": "You are a negotiation analyst. Respond with ONLY valid JSON.",
            },
            {"role": "user", "content": filled_prompt},
        ],
    )

    raw = response.choices[0].message.content.strip()
    raw = raw.removeprefix("```json").removesuffix("```").strip()

    try:
        result = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"LLM returned invalid JSON for '{prompt_key}':\n{raw[:500]}\nError: {e}"
        )

    usage = response.usage
    result["_meta"] = {
        "model": model,
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
    }

    return result