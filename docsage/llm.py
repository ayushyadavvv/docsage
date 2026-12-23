"""A small client for any OpenAI-compatible chat service."""

import httpx

from . import config


class LLMError(Exception):
    """The language model could not be reached or refused. Safe to show to the user."""


def available() -> bool:
    return bool(config.LLM_MODEL)


def chat(system: str, user: str, max_tokens: int = 400) -> str:
    headers = {"Authorization": f"Bearer {config.LLM_API_KEY}"} if config.LLM_API_KEY else {}
    try:
        reply = httpx.post(
            f"{config.LLM_BASE_URL}/chat/completions",
            headers=headers,
            timeout=180,
            json={
                "model": config.LLM_MODEL,
                "temperature": 0,  # facts, not creativity
                "max_tokens": max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            },
        )
        reply.raise_for_status()
        return (reply.json()["choices"][0]["message"]["content"] or "").strip()
    except httpx.HTTPStatusError as exc:
        raise LLMError(f"The language model returned error {exc.response.status_code}.") from exc
    except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
        raise LLMError("The language model could not be reached.") from exc
